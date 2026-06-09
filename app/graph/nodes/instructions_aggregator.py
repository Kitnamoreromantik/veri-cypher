from langchain_core.messages import HumanMessage, SystemMessage
from utils.code import try_invoke_with_retries
from utils.logger import logger
from utils.session import get_llm_nodes, get_session

from .base import node
from ..states.state import MyState

from rich import print
from rich.panel import Panel


@node("🪢 Feedback aggregator")
async def aggregate_instructions(state: MyState):
    """
    Given the query feedback from the Evaluator and the likely hallucination fixe instructions from the Validation module,
    aggregate both sources into a single, coherent, and non-contradictory instruction for the query generator
    to revise and regenerate the Cypher query.
    """
    user_question = state.user_messages
    query_feedback = state.query_feedback
    hallucination_fix_instructions = state.hallucination_fix_instructions

    user_session = get_session()
    llm_nodes = get_llm_nodes()
    model = user_session.get(llm_nodes.by_label["Instruction aggregator"].model_key)
    system_prompt = user_session.get(
        llm_nodes.by_label["Instruction aggregator"].sys_prompt.key
    )
    user_prompt_template = user_session.get(
        llm_nodes.by_label["Instruction aggregator"].usr_prompt_template.key
    )

    user_prompt = user_prompt_template.format(
        user_question=user_question[0].content,
        evaluator_feedback=query_feedback,
        validation_feedback=hallucination_fix_instructions,
    )

    payload = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    aggregated_instructions = await try_invoke_with_retries(
        model,
        payload,
        max_retries=user_session.get("max_llm_api_error_retries"),
        timeout_seconds=user_session.get("llm_request_timeout_seconds"),
        node_name="Feedback aggregator",
    )
    aggregated_text = (
        aggregated_instructions.content
        if aggregated_instructions is not None
        else "No aggregated feedback available after LLM API retries."
    )

    logger.info(f"🪢 Feedback aggregator: {aggregated_text}")
    print(
        Panel(
            f"{aggregated_text}",
            title="🪢 Feedback aggregator",
            title_align="left",
            expand=False,
        )
    )

    return MyState(
        user_messages=state.user_messages,
        query=state.query,
        query_feedback=aggregated_text,
        query_evaluation=state.query_evaluation,
        query_routing_decision=state.query_routing_decision,
    )
