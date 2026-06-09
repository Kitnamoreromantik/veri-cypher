import asyncio

from langchain_core.messages import AIMessage, SystemMessage
from rich import print
from rich.panel import Panel

from utils.code import clean_llm_code, try_invoke_with_retries
from utils.logger import logger
from utils.session import get_llm_nodes, get_session

from ..base import node
from ...states.state import MyState


MODEL_LABEL = "Interpreter model"
DEBUG_INTERPRETATION = "Test interpretation."


def _build_payload(
    state: MyState, system_prompt: str
) -> list[SystemMessage | AIMessage]:
    input_message = (
        f"User question: {state.user_messages[0].content} \n "
        f"Query result: {state.query_result}"
    )
    return [
        SystemMessage(content=system_prompt),
        AIMessage(content=input_message),
    ]


def _print_interpretation(interpretation: str) -> None:
    print(
        Panel(
            interpretation.strip(),
            title="📝 Interpreter",
            title_align="center",
            expand=False,
        )
    )


def _state_with_interpretation(state: MyState, interpretation) -> MyState:
    return MyState(
        user_messages=state.user_messages,
        query=state.query,
        query_explanation=state.query_explanation,
        query_result=state.query_result,
        response_interpretation=interpretation,
    )


@node("📝 Interpreter")
async def interpret_query_result(state: MyState) -> MyState:
    """
    Ask LLM to answer in natural language a user question given the query result.
    """
    user_session = get_session()
    model_config = get_llm_nodes().by_label[MODEL_LABEL]
    model = user_session.get(model_config.model_key)
    system_prompt = user_session.get(model_config.sys_prompt.key)
    payload = _build_payload(state, system_prompt)

    if user_session.get("debug_mode"):
        await asyncio.sleep(delay=0.1)
        interpretation = AIMessage(content=DEBUG_INTERPRETATION)
        logger.info("Interpretation: {}", interpretation)
    else:
        interpretation_raw = await try_invoke_with_retries(
            model,
            payload,
            max_retries=user_session.get("max_llm_api_error_retries"),
            timeout_seconds=user_session.get("llm_request_timeout_seconds"),
            node_name="Query interpreter",
        )
        if interpretation_raw is None:
            interpretation = "LLM interpretation unavailable after API retries."
        else:
            interpretation = clean_llm_code(interpretation_raw.content)

        # logger.info("Interpreter LLM result metadata:\n\t{}", dump_pretty_json(interpretation.response_metadata))
        logger.info("📝 Interpreter: {}", interpretation)
        _print_interpretation(interpretation)

    return _state_with_interpretation(state, interpretation)
