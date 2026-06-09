from langchain_core.messages import HumanMessage, SystemMessage
from utils.logger import dump_pretty_json, logger
from utils.session import get_llm_nodes, get_session

from .base import node
from ..states.state import MySubgraphState
from utils.code import try_invoke_with_retries

from rich import print
from rich.panel import Panel

from utils.code import parse_llm_structured_output


@node("🔧 Validation module: Query entities extractor")
async def extract_named_entities(state: MySubgraphState):
    """
    LLM extracts entities from the Cypher query.
    """
    user_session = get_session()
    llm_nodes = get_llm_nodes()
    model = user_session.get(llm_nodes.by_label["Extractor model"].model_key)

    system_prompt = user_session.get(llm_nodes.by_label["Extractor model"].sys_prompt.key)
    user_prompt_template = user_session.get("query_extractor_usr_msg_template")

    user_prompt = user_prompt_template.format(query=state.query)

    payload = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    # logger.info("Payload sent to the query extractor LLM:\n{}", payload)
    # extracted_entities = await model.ainvoke(payload)
    extracted_entities_raw = await try_invoke_with_retries(
        model,
        payload,
        max_retries=user_session.get("max_llm_api_error_retries"),
        timeout_seconds=user_session.get("llm_request_timeout_seconds"),
        node_name="Query entities extractor",
    )
    extracted_entities = (
        parse_llm_structured_output(extracted_entities_raw.content)
        if extracted_entities_raw is not None
        else None
    )

    logger.info(f"Extracted entities:\n{extracted_entities}")

    print(
        Panel(
            f"Extracted entities:\n\n{dump_pretty_json(extracted_entities)}",
            title="🔧 Validation module: Query entities extractor",
            title_align="left",
            expand=False,
        )
    )

    return MySubgraphState(
        query=state.query,
        extracted_entities=extracted_entities
        if extracted_entities is not None
        else None,
    )
