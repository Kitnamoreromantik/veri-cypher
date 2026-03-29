import asyncio
import httpx
import ssl
import json
import settings
import os
from datetime import datetime
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from graph.nodes import (
    evaluate_query, 
    generate_cypher_query, 
    interpret_query_result, 
    run_memgraph_query, 
    extract_named_entities, 
    check_query_entities, 
    fixing_instructions_generator,                      
    aggregate_instructions,
    )
from graph.edges import route_query
from graph.states.state import MyState, MySubgraphState
from utils.session import initialize_session
from rich.panel import Panel
from rich import print

from utils.logger import (
    configure_logger,
    logger,
    dump_pretty_json,
    recursive_serialize,
    configure_printing_to_cli_and_file,
    log_banner,
    )

import warnings

configure_logger()
console = configure_printing_to_cli_and_file()

def initialize_graph():
    """
    Initializes the LLM-based LangGraph workflow for Cypher QA system.

    Returns:
        graph (StateGraph): A compiled state graph with memory checkpointing.
    """

    # Subgraph for validation of query named entities
    subgraph_builder = StateGraph(MySubgraphState)
    subgraph_builder.add_node("Named entities extractor", extract_named_entities)
    subgraph_builder.add_node("Named entities checker", check_query_entities)
    subgraph_builder.add_node("Instructions generator", fixing_instructions_generator)

    subgraph_builder.add_edge(START, "Named entities extractor")
    subgraph_builder.add_edge("Named entities extractor", "Named entities checker")
    subgraph_builder.add_edge("Named entities checker", "Instructions generator")
    subgraph_builder.add_edge("Instructions generator", END)

    subgraph = subgraph_builder.compile()

    # Main graph
    builder = StateGraph(MyState)

    builder.add_node("🤖 Query generator", generate_cypher_query)
    builder.add_node("🔄 Executor", run_memgraph_query)
    builder.add_node("⚖️ Query evaluator", evaluate_query)
    builder.add_node("🔧 Validation module", subgraph)
    builder.add_node("📝 Interpreter", interpret_query_result)
    builder.add_node("🪢 Feedback aggregator", aggregate_instructions)  
    
    builder.add_edge(START, "🤖 Query generator")
    builder.add_edge("🤖 Query generator", "🔄 Executor")
    builder.add_edge("🔄 Executor", "⚖️ Query evaluator")
    builder.add_conditional_edges(
        "⚖️ Query evaluator",
        route_query,
        {
            "Accept": "📝 Interpreter",
            "Error or empty result": "🔧 Validation module",
            "Logical flaw or incomplete": "🤖 Query generator",
        },
    )
    builder.add_edge("🔧 Validation module", "🪢 Feedback aggregator")
    builder.add_edge("🪢 Feedback aggregator", "🤖 Query generator")
    builder.add_edge("📝 Interpreter", END)

    warnings.simplefilter("error", SyntaxWarning)
    graph = builder.compile(checkpointer=MemorySaver())
    with open("main_workflow.png", "wb") as f:
        f.write(graph.get_graph().draw_mermaid_png())

    return graph


async def run_single_question(graph, question, question_number, max_attempts=3):
    """
    Runs a single QA example through the LangGraph pipeline.

    Args:
        graph (StateGraph): Compiled LangGraph instance.
        question (str): User question.

    Returns:
        str: Final interpreted result.
    """
    print("\n")
    log_banner(f"QUESTION {question_number}: {question}", 100, "-")
    console.rule(f"[bold red]QUESTION {question_number}: {question}")

    initial_state = MyState(user_messages=[HumanMessage(content=question)])
    logger.info(f"Initial LangGraph state:\n\t{initial_state.to_pretty_json()}")

    config = RunnableConfig(callbacks=[], configurable={"thread_id": f"thread_{hash(question)}"})
    final_state = None
    attempts = 0
    state_counter = 1
    async for state in graph.astream(initial_state, config=config):
        logger.info(f"Output state:\n\t{dump_pretty_json(recursive_serialize(state))}")
        state_memory = graph.get_state(config=config)
        logger.info(f"Memory state {state_counter}: {state_memory}")
        final_state = state
        state_counter += 1

        # Count each full query attempt (i.e., runner executed) to limit if no convergence:
        if "🔄 Executor" in state:
            attempts += 1
            print(f"Query execution attempts made: {attempts}\n")

            if attempts > max_attempts:
                logger.warning(f"Max query attempts ({attempts}) reached without acceptance. Stopped.")
                print(Panel(f"Max query attempts ({attempts}) reached without acceptance. Stopped.", title="WARNING", title_align="center", expand=False))
                return None, final_state.get("🔄 Executor", {}).get("query", None)

    return final_state.get("📝 Interpreter", {}).get("response_interpretation", None), \
           final_state.get("📝 Interpreter", {}).get("query", None)


async def run_benchmark(input_path: str, output_path: str, model_index: int):
    logger.info(f"Dataset: {settings.INPUT_DATA_PATH}")
    logger.info(f"Output to: {settings.OUTPUT_RESULTS_PATH}")

    with open(input_path, "r") as f:
        qa_data = json.load(f)

    results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base, ext = os.path.splitext(output_path)
    output_path_with_timestamp = f"{base}_{timestamp}{ext}"

    example_n = 1
    for example in qa_data:
        initialize_session(model_index)
        graph = initialize_graph()
        attempts = 0  # Count attempts to run the question if LLM API fails
        max_retries = 5
        while attempts < max_retries:
            try:
                result, query  = await run_single_question(
                    graph,
                    example["question"],
                    example_n,
                    max_attempts=settings.MAX_QUERY_GENERATION_ATTEMPTS
                )
                break  # success
            # except (httpx.ConnectTimeout, httpx.HTTPStatusError, httpx.ReadTimeout, RuntimeError, ssl.SSLWantReadError) as e:  # in case of LLM timeout restart answering the question from scratch
            except Exception as e: # in case of any exception restart answering the question from scratch
                error_name = type(e).__name__
                attempts += 1
                # print(f"LLM API exception occured! {error_name}. Will retry answering the question: attempt {attempts} out of {max_retries}")
                print(Panel(f"LLM API exception occured! {error_name}.\nWill retry answering the question: attempt {attempts} out of {max_retries}", title="WARNING", title_align="center", expand=False))
                logger.error(f"LLM API exception occured! {error_name}.\nWill retry answering the question: attempt {attempts} out of {max_retries}")
                if attempts == max_retries:
                    result, query = "Max re-run attempts achieved", None

        results.append({
            "question": example["question"],
            "expected_answer": example["answer"],
            "expected_code": example.get("code"),
            "predicted_answer": result,
            "predicted_code": query,
        })
        example_n += 1
        with open(output_path_with_timestamp, "w") as f:
            json.dump(results, f, indent=4)


if __name__ == "__main__":
    asyncio.run(run_benchmark(settings.INPUT_DATA_PATH, settings.OUTPUT_RESULTS_PATH, settings.MODEL_INDEX))
