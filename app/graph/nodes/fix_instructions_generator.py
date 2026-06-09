from langchain_core.messages import HumanMessage, SystemMessage
from utils.code import try_invoke_with_retries
from utils.logger import logger
from utils.session import get_llm_nodes, get_session

from .base import node
from ..states.state import MySubgraphState

from rich import print
from rich.panel import Panel


def has_validation_findings(state: MySubgraphState) -> bool:
    return bool(
        state.node_labels_validation_res
        or state.node_props_validation_res
        or state.relationships_validation_res
    )


@node("🔧 Validation module: Instructions generator")
async def fixing_instructions_generator(state: MySubgraphState):
    """
    Given the named entities validation results, LLM generates instructions to fix revealed hallucinations.
    """
    if not has_validation_findings(state):
        return MySubgraphState(
            query=state.query,
            hallucination_fix_instructions="No hallucinations identified, no instructions needed.",
        )

    user_session = get_session()
    llm_nodes = get_llm_nodes()
    model = user_session.get(llm_nodes.by_label["Instructions generator"].model_key)
    system_prompt = user_session.get(
        llm_nodes.by_label["Instructions generator"].sys_prompt.key
    )
    user_prompt_template = user_session.get(
        llm_nodes.by_label["Instructions generator"].usr_prompt_template.key
    )

    user_prompt = user_prompt_template.format(
        nodes_labels_validation_results=state.node_labels_validation_res,
        nodes_properties_validation_results=state.node_props_validation_res,
        relationships_validation_results=state.relationships_validation_res,
    )

    payload = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    instructions = await try_invoke_with_retries(
        model,
        payload,
        max_retries=user_session.get("max_llm_api_error_retries"),
        timeout_seconds=user_session.get("llm_request_timeout_seconds"),
        node_name="Validation instructions generator",
    )
    instructions_text = (
        instructions.content
        if instructions is not None
        else "No hallucination fix instructions available after LLM API retries."
    )

    print(
        Panel(
            f"{instructions_text}",
            title="🔧 Validation module: Instructions generator",
            title_align="left",
            expand=False,
        )
    )

    logger.info(f"Instructions generator: {instructions_text}")

    return MySubgraphState(
        query=state.query,
        hallucination_fix_instructions=instructions_text,
    )
