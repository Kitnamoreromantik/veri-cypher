from langchain_core.messages import HumanMessage, SystemMessage
from llm.registry import LLM_NODES
from utils.logger import logger
from utils.session import get_session

from .base import node
from ..states.state import MySubgraphState

from rich import print
from rich.panel import Panel


@node("🔧 Validation module: Instructions generator")
async def fixing_instructions_generator(state: MySubgraphState):
    """
    Given the named entities validation results, LLM generates instructions to fix revealed hallucinations.
    """
    if not state.node_labels_validation_res and not state.node_props_validation_res:
        return MySubgraphState(
            query=state.query,
            hallucination_fix_instructions="No hallucinations identified, no instructions needed."
        )

    user_session = get_session()
    model = user_session.get(LLM_NODES.by_label["Instructions generator"].model_key)
    system_prompt = user_session.get(LLM_NODES.by_label["Instructions generator"].sys_prompt.key)
    user_prompt_template = user_session.get(LLM_NODES.by_label["Instructions generator"].usr_prompt_template.key)

    user_prompt = user_prompt_template.format(
        nodes_labels_validation_results=state.node_labels_validation_res,
        nodes_properties_validation_results=state.node_props_validation_res,
        relationships_validation_results=state.relationships_validation_res,
    )

    payload = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    instructions = await model.ainvoke(payload)

    print(Panel(
        f"{instructions.content}", 
        title="🔧 Validation module: Instructions generator", 
        title_align="left", 
        expand=False)
        )

    logger.info(f"Instructions generator: {instructions.content}")

    return MySubgraphState(
        query=state.query,
        hallucination_fix_instructions=instructions.content,
    )
