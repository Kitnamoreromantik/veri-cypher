import textwrap

from langchain_core.messages import HumanMessage, SystemMessage
from utils.logger import logger
from utils.session import get_llm_nodes, get_session

from .base import node
from ..routing import infer_query_routing_decision
from ..states.state import MyState
from utils.code import try_invoke_with_retries

from rich import print
from rich.panel import Panel


@node("⚖️ Query evaluator")
async def evaluate_query(state: MyState):
    """LLM evaluates the Cypher query."""
    user_session = get_session()
    llm_nodes = get_llm_nodes()

    model = user_session.get(llm_nodes.by_label["Critic model"].model_key)
    system_prompt = user_session.get(llm_nodes.by_label["Critic model"].sys_prompt.key)
    user_prompt_template = user_session.get("query_eval_usr_msg_template")

    user_prompt = user_prompt_template.format(
        messages=state.user_messages,
        query=state.query,
        query_explanation=state.query_explanation,
        query_result=state.query_result,
    )

    payload = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    logger.debug(f"Payload sent to the query evaluator LLM:\n{payload}")

    evaluation = await try_invoke_with_retries(
        model,
        payload,
        max_retries=user_session.get("max_llm_api_error_retries"),
        timeout_seconds=user_session.get("llm_request_timeout_seconds"),
        node_name="Query evaluator",
    )

    if evaluation is not None:
        evaluation_clean = textwrap.dedent(evaluation.evaluation).strip()
        feedback_clean = textwrap.dedent(evaluation.feedback).strip()
        llm_routing_decision = getattr(evaluation, "routing_decision", None)

    else:
        evaluation_clean = "Error or empty"
        feedback_clean = "No feedback provided from LLM"
        llm_routing_decision = None

    routing_decision = infer_query_routing_decision(
        evaluation_clean,
        state.query_result,
        llm_routing_decision,
    )

    print(
        Panel(
            f"Evaluation: {evaluation_clean}\n"
            f"Route: {routing_decision}\n\n"
            f"Feedback:\n{feedback_clean}",
            title="⚖️ Query evaluator",
            title_align="left",
            expand=False,
        )
    )

    logger.info(f"Evaluation: {evaluation_clean}")
    logger.info(f"Routing decision: {routing_decision}")
    logger.info(f"Feedback: {feedback_clean}")

    return MyState(
        user_messages=state.user_messages,
        query=state.query,
        query_evaluation=evaluation_clean,
        query_routing_decision=routing_decision,
        query_feedback=feedback_clean,
        query_explanation=state.query_explanation,
        query_result=state.query_result,
    )
