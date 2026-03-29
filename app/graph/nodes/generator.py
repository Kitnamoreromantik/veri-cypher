import asyncio
from rich import print
from rich.panel import Panel
from rich.console import Console

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from llm.registry import LLM_NODES
from settings import DEBUG_MODE
from utils.logger import log_banner, logger
from utils.session import get_session

from .base import node
from ..states.state import MyState
from utils.code_parse import parse_llm_structured_output

console = Console()

from rich.syntax import Syntax

def clean_llm_code(code: str) -> str:
    return (
        code.replace("\\n", " ")
            .replace("\n", " ")
            .replace("\\t", " ")
            .replace("\t", " ")
            .replace("\\\"", "\"")
            .replace("\\\\", "\\")
            .strip()
    )


@node("🤖 Query generator")
async def generate_cypher_query(state):
    """
    LangGraph node that generates a Cypher query through an LLM client,
    based on the user message and the IFC graph schema.
    Applied the "structured output" concept to get both the query generated and motivation.

    Args:
        state (MyState): Current graph execution state containing the initial state.

    Returns:
        MyState: Updated state with the generated query and possibly explanations.
    """
    user_session = get_session()

    attempt_n = user_session.get("attempts_counter") + 1
    user_session.set("attempts_counter", attempt_n)

    logger.info(f"Query generation attempt: {attempt_n}")
    print(f"Query generation attempt: {attempt_n}\n")

    MODEL = "Generator model" 

    model = user_session.get(LLM_NODES.by_label[MODEL].model_key)
    user_input = state.user_messages[-1].content
    system_prompt = user_session.get(LLM_NODES.by_label[MODEL].sys_prompt.key)

    payload = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_input),
    ]
    # serialisable = [m.pretty_repr() if isinstance(m, BaseMessage) else str(m) for m in payload]

    if state.query_evaluation:
        payload[-1].content += f"\n If you read this, it means that you alredy tried to generate a query at the prevous step answering this user question:\n{state.query}\n \
                                    ### But this query got the following EVALUATION: \n {state.query_evaluation}.\
                                    If it was not accepted, you should re-generate the query. \
                                    If it was evaluated as Incorrect - try to develop query using advanced expressions. But be critical and THINK ABOUT ANSWERING THE USER QUESTION!"

    if state.query_feedback:
        payload[-1].content += f"\n ### This query got the following GENERAL FEEDBACK: \n {state.query_feedback}."

    # if state.hallucination_fix_instructions:
    #     payload[-1].content += f"\n ### This generated at the previous iteration query received \
    #                                 also the following CONCRETE FIX INSTRUCTIONS: \n {state.hallucination_fix_instructions}"

    # logger.info("Payload sent to the query generator LLM:\n{}", serialisable[0] + "\n" + serialisable[1])

    if DEBUG_MODE:
        state.user_messages = [HumanMessage(content="What is the building address?")]
        await asyncio.sleep(delay=0.1)
        # Some  errors are injected to invoke the Validation subgraph:
        code = "MATCH (b:IfcBuuilding)-[:BUILDINGADDRESSES]->(a:IfcPostalAddress)\nRETURN a.Addresses, a.Country, a.Region, a.town WHERE a.Country = 'Russia'"
        clean_code = clean_llm_code(code)
        code_explanation = "Test explanation"
    else:
        full_response = await model.ainvoke(payload)

        # full_response = parse_llm_structured_output(raw_response.content)
        # logger.info("The LLM-generated full_response:\n\t{}", full_response)
        # raw_code, code_explanation = full_response.code, full_response.code_explanation

        if full_response:  # LLM returned something
            # clean_code = clean_llm_code(full_response["code"]).strip()
            # code_explanation = full_response["code_explanation"].strip()

            clean_code = clean_llm_code(full_response.code).strip()
            code_explanation = full_response.code.strip()

            # Create syntax-highlighted code block
            syntax = Syntax(
                clean_code, 
                "cypher", 
                theme="monokai", 
                line_numbers=False, 
                word_wrap=True
            )
            print(Panel(
                syntax, 
                title="🤖 Query generator", 
                title_align="left", 
                expand=False)
            )

        else:
            clean_code = None
            code_explanation = None

    logger.info(f"LLM-generated query: {clean_code}")
    logger.info(f"Explanation of the LLM-generated query: {code_explanation}")
    
    return MyState(
        user_messages=state.user_messages,
        query=clean_code,
        query_explanation=code_explanation,
    )
