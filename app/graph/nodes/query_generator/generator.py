import asyncio
from pathlib import Path

from rich import print
from rich.panel import Panel
from rich.syntax import Syntax

from utils.code import clean_llm_code, try_invoke_with_retries
from langchain_core.messages import HumanMessage, SystemMessage
from utils.logger import logger
from utils.session import get_llm_nodes, get_session

from ..base import node
from ...states.state import MyState

MODEL_LABEL = "Generator model"
PROMPT_DIR = Path(__file__).parent


def _load_prompt(filename: str) -> str:
    return (PROMPT_DIR / filename).read_text(encoding="utf-8")


QUERY_EVALUATION_PROMPT = _load_prompt("query_evaluation_prompt.txt")
QUERY_FEEDBACK_PROMPT = _load_prompt("query_feedback_prompt.txt")


def _add_retry_context(message: HumanMessage, state: MyState) -> None:
    if state.query_evaluation:
        message.content += QUERY_EVALUATION_PROMPT.format(
            # query=state.user_messages[-1].content,
            query_evaluation=state.query_evaluation,
        )
    if state.query_feedback:
        message.content += QUERY_FEEDBACK_PROMPT.format(
            query_feedback=state.query_feedback,
        )


def _print_generated_query(query: str) -> None:
    syntax = Syntax(
        query,
        "cypher",
        theme="monokai",
        line_numbers=False,
        word_wrap=True,
    )
    print(
        Panel(
            syntax,
            title="🤖 Query generator",
            title_align="left",
            expand=False,
        )
    )


@node("🤖 Query generator")
async def generate_cypher_query(state):
    """
    LangGraph node where LLM generates a Cypher query based on the user message and the graph schema.
    With the structured output returns both the synthesized Cypher query and motivation.

    Args:
        state (MyState): Current graph execution state containing the initial state.

    Returns:
        MyState: Updated state with the generated query and possibly explanations.
    """
    user_session = get_session()
    llm_nodes = get_llm_nodes()
    attempt_n = user_session.get("attempts_counter") + 1
    user_session.set("attempts_counter", attempt_n)
    model = user_session.get(llm_nodes.by_label[MODEL_LABEL].model_key)

    logger.info(f"Query generation attempt: {attempt_n}")
    print(f"Query generation attempt: {attempt_n}\n")

    user_input = state.user_messages[-1].content
    system_prompt = user_session.get(llm_nodes.by_label[MODEL_LABEL].sys_prompt.key)
    payload = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_input),
    ]
    _add_retry_context(payload[-1], state)

    print(Panel(payload[-1].content, title="Prompt for the query generator", title_align="left"))

    # if state.hallucination_fix_instructions:
    #     payload[-1].content += f"\n ### This generated at the previous iteration query received \
    #                             also the following CONCRETE FIX INSTRUCTIONS: \n {state.hallucination_fix_instructions}"

    if user_session.get("debug_mode"):
        state.user_messages = [HumanMessage(content="What is the building address?")]
        await asyncio.sleep(delay=0.1)
        code = (
            "MATCH (b:IfcBuuilding)-[:BUILDINGADDRESSES]->(a:IfcPostalAddress)\n"
            "RETURN a.Addresses, a.Country, a.Region, a.town WHERE a.Country = 'Sweden'"
        )
        clean_code = clean_llm_code(code)
        code_explanation = "Test explanation"
    else:
        full_response = await try_invoke_with_retries(
            model,
            payload,
            max_retries=user_session.get("max_llm_api_error_retries"),
            timeout_seconds=user_session.get("llm_request_timeout_seconds"),
            node_name="Query generator",
        )
        if full_response:  # LLM returned something
            clean_code = clean_llm_code(full_response.code).strip()
            code_explanation = full_response.code_explanation.strip()
            _print_generated_query(clean_code)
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
