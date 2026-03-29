from langchain_core.messages import HumanMessage, SystemMessage
from llm.registry import LLM_NODES
from utils.logger import logger
from utils.session import get_session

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
    model = user_session.get(LLM_NODES.by_label["Instruction aggregator"].model_key)
    system_prompt = user_session.get(LLM_NODES.by_label["Instruction aggregator"].sys_prompt.key)
    user_prompt_template = user_session.get(LLM_NODES.by_label["Instruction aggregator"].usr_prompt_template.key)


    user_prompt = user_prompt_template.format(
        user_question=user_question[0].content,
        evaluator_feedback=query_feedback,
        validation_feedback=hallucination_fix_instructions,
    )

    payload = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    aggregated_instructions = await model.ainvoke(payload)

    logger.info(f"🪢 Feedback aggregator: {aggregated_instructions.content}")
    print(Panel(
        f"{aggregated_instructions.content}", 
        title="🪢 Feedback aggregator", 
        title_align="left", 
        expand=False)
        )

    return MyState(
        user_messages=state.user_messages,
        query=state.query,
        query_feedback=aggregated_instructions.content,
        query_evaluation=state.query_evaluation,
    )
