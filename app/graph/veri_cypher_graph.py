import warnings

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .edges import route_query
from .nodes import (
    aggregate_instructions,
    check_query_entities,
    evaluate_query,
    extract_named_entities,
    fixing_instructions_generator,
    run_memgraph_query,
)
from .nodes.query_generator.generator import generate_cypher_query
from .states.state import MyState, MySubgraphState


def initialize_graph():
    """
    Initializes the LLM-based LangGraph workflow for Cypher QA.

    Returns:
        graph (StateGraph): A compiled state graph with memory checkpointing.
    """
    # Subgraph for validation of query named entities:
    subgraph_builder = StateGraph(MySubgraphState)

    subgraph_builder.add_node("Named entities extractor", extract_named_entities)
    subgraph_builder.add_node("Named entities checker", check_query_entities)
    subgraph_builder.add_node("Instructions generator", fixing_instructions_generator)

    subgraph_builder.add_edge(START, "Named entities extractor")
    subgraph_builder.add_edge("Named entities extractor", "Named entities checker")
    subgraph_builder.add_edge("Named entities checker", "Instructions generator")
    subgraph_builder.add_edge("Instructions generator", END)

    subgraph = subgraph_builder.compile()

    # Main graph:
    builder = StateGraph(MyState)

    builder.add_node("🤖 Query generator", generate_cypher_query)
    builder.add_node("🔄 Executor", run_memgraph_query)
    builder.add_node("⚖️ Query evaluator", evaluate_query)
    builder.add_node("🔧 Validation module", subgraph)
    builder.add_node("🪢 Feedback aggregator", aggregate_instructions)

    builder.add_edge(START, "🤖 Query generator")
    builder.add_edge("🤖 Query generator", "🔄 Executor")
    builder.add_edge("🔄 Executor", "⚖️ Query evaluator")
    builder.add_conditional_edges(
        "⚖️ Query evaluator",
        route_query,
        {
            "Accept": END,
            "Validate entities": "🔧 Validation module",
            "Revise query": "🤖 Query generator",
        },
    )
    builder.add_edge("🔧 Validation module", "🪢 Feedback aggregator")
    builder.add_edge("🪢 Feedback aggregator", "🤖 Query generator")

    warnings.simplefilter("error", SyntaxWarning)
    graph = builder.compile(checkpointer=MemorySaver())
    # with open("main_workflow.png", "wb") as f:
    #     f.write(graph.get_graph().draw_mermaid_png())

    return graph
