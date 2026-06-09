import json
from typing import Any

from gqlalchemy import Memgraph
from rich import print
from rich.panel import Panel
from utils.logger import logger
from utils.session import get_session

from .base import node
from ..states.state import MyState


MAX_DISPLAY_LINES = 40
MAX_LOG_RESULT_ROWS = 25
MAX_LOG_RESULT_CHARS = 20_000
MAX_VERIFIER_RESULT_ROWS = 1_000
MAX_VERIFIER_RESULT_CHARS = 120_000
LLM_VERIFIED_WORKFLOWS = {
    "veri_cypher",
    "veri_cypher_no_entity_check",
}


def _require_session_value(key: str):
    user_session = get_session()
    value = user_session.get(key) if user_session is not None else None
    if value is None:
        raise RuntimeError(
            f"Missing session value '{key}'. It must come from the experiment YAML."
        )
    return value


def _json_serializable(value: Any) -> Any:
    """Convert Memgraph results into values that can be written as JSON."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _guards_llm_verifier_result() -> bool:
    user_session = get_session()
    workflow = user_session.get("graph_workflow") if user_session is not None else None
    return workflow in LLM_VERIFIED_WORKFLOWS


def _oversized_result_error(
    *,
    rows_seen: int,
    serialized_chars_seen: int,
) -> list[dict[str, str]]:
    return [
        {
            "error": (
                "Query result too large for verifier prompt: exceeded "
                f"{MAX_VERIFIER_RESULT_ROWS} rows or "
                f"{MAX_VERIFIER_RESULT_CHARS} serialized characters "
                f"(saw at least {rows_seen} rows and "
                f"{serialized_chars_seen} serialized characters). "
                "The generated query likely returned an overly broad result; "
                "revise it to add the required filters or return a smaller "
                "targeted answer."
            )
        }
    ]


def _execute_query_with_optional_verifier_guard(db: Memgraph, query: str):
    guard_for_verifier = _guards_llm_verifier_result()
    if not guard_for_verifier:
        return _json_serializable(list(db.execute_and_fetch(query)))

    rows = []
    serialized_chars = 2  # opening and closing list brackets
    for raw_row in db.execute_and_fetch(query):
        row = _json_serializable(raw_row)
        row_chars = len(json.dumps(row, ensure_ascii=False, default=str))
        next_row_count = len(rows) + 1
        next_serialized_chars = serialized_chars + row_chars + 2
        if (
            next_row_count > MAX_VERIFIER_RESULT_ROWS
            or next_serialized_chars > MAX_VERIFIER_RESULT_CHARS
        ):
            return _oversized_result_error(
                rows_seen=next_row_count,
                serialized_chars_seen=next_serialized_chars,
            )
        rows.append(row)
        serialized_chars = next_serialized_chars
    return rows


def _format_query_result_preview(query_result: Any) -> str:
    omitted_rows = 0
    value_to_format = query_result
    if isinstance(query_result, list) and len(query_result) > MAX_LOG_RESULT_ROWS:
        omitted_rows = len(query_result) - MAX_LOG_RESULT_ROWS
        value_to_format = query_result[:MAX_LOG_RESULT_ROWS]

    try:
        formatted = json.dumps(value_to_format, indent=4, ensure_ascii=False)
    except Exception:
        formatted = str(value_to_format)

    truncated_chars = 0
    if len(formatted) > MAX_LOG_RESULT_CHARS:
        truncated_chars = len(formatted) - MAX_LOG_RESULT_CHARS
        formatted = formatted[:MAX_LOG_RESULT_CHARS]

    lines = formatted.splitlines()
    truncated_lines = len(lines) > MAX_DISPLAY_LINES
    if truncated_lines:
        lines = lines[:MAX_DISPLAY_LINES] + ["..."]

    if omitted_rows:
        lines.append(
            f"[Output truncated: showing {MAX_LOG_RESULT_ROWS} of "
            f"{len(query_result)} rows; omitted {omitted_rows} rows]"
        )
    if truncated_chars:
        lines.append(
            f"[Output truncated: omitted {truncated_chars} serialized characters]"
        )
    elif truncated_lines and not omitted_rows:
        lines.append("[Output truncated]")

    return "\n".join(lines)


@node("🔄 Executor")
async def run_memgraph_query(state: MyState):
    """
    Executes the Cypher query stored in the state using Memgraph and returns the result.

    Args:
        state (MyState): Current graph execution state containing the query.

    Returns:
        MyState: Updated state with the query result or error message.
    """
    if not state.query:
        return {"query_result": [{"error": "Empty query"}]}

    db = Memgraph(
        host=_require_session_value("memgraph_host"),
        port=_require_session_value("memgraph_port"),
    )
    try:
        query_result = _execute_query_with_optional_verifier_guard(db, state.query)
    except Exception as exc:
        logger.error("{}", exc)
        query_result = [{"error": f"Memgraph returned the exception: {exc}"}]

    display_text = _format_query_result_preview(query_result)
    logger.info(f"🔄 Executor:\n{display_text}")

    print(
        Panel(
            f"Query executor:\n{display_text}",
            title="🔄 Executor",
            title_align="center",
            expand=False,
        )
    )

    return MyState(
        user_messages=state.user_messages,
        query=state.query,
        query_explanation=state.query_explanation,
        query_result=query_result,
    )
