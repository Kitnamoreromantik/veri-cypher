import asyncio

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from llm.registry import LLM_NODES
from settings import DEBUG_MODE
from utils.logger import dump_pretty_json, log_banner, logger, recursive_serialize
from utils.session import get_session

from .base import node
from ..states.state import MyState

from .generator import clean_llm_code

from rich import print
from rich.panel import Panel



@node("📝 Interpreter")
async def interpret_query_result(state):
    """
    Ask LLM to answer in natural language a user question given the query result.
    """
    user_session = get_session()
    model = user_session.get(LLM_NODES.by_label["Interpreter model"].model_key)
    
    system_prompt = user_session.get(LLM_NODES.by_label["Interpreter model"].sys_prompt.key)
    input_message = f"User question: {state.user_messages[0].content} \n Query result: {state.query_result}"
    payload = [
        SystemMessage(content=system_prompt),
        AIMessage(content=input_message),
    ]
    # Convert to serializable dicts:
    serialisable = [m.pretty_repr() if isinstance(m, BaseMessage) else str(m) for m in payload]
    # logger.info("Payload sent to the query interpreter LLM:\n{}", serialisable[0] + "\n" + serialisable[1])

    if DEBUG_MODE:
        await asyncio.sleep(delay=0.1)
        interpretation = AIMessage(content="Test interpretation.")
        logger.info("Interpretation: {}}", interpretation)
    else:
        interpretation_raw = await model.ainvoke(payload)  # TODO: tokens streaming
        interpretation = clean_llm_code(interpretation_raw.content)

        # logger.info("Interpreter LLM result metadata:\n\t{}", dump_pretty_json(interpretation.response_metadata))
        logger.info("📝 Interpreter: {}", interpretation)
        print(Panel(
            f"{interpretation.strip()}", 
            title="📝 Interpreter", 
            title_align="center", 
            expand=False)
            )

    return MyState(
        user_messages=state.user_messages,
        query=state.query,
        query_explanation=state.query_explanation,
        query_result=state.query_result,
        response_interpretation=interpretation,
    )
