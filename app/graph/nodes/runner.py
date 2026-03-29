import json

from gqlalchemy import Memgraph
from utils.logger import logger

from .base import node
from ..states.state import MyState

from rich import print
from rich.panel import Panel


@node("🔄 Executor")
async def run_memgraph_query(state):
    """
    Executes the Cypher query stored in the state using Memgraph and returns the result.

    Args:
        state (MyState): Current graph execution state containing the query.

    Returns:
        MyState: Updated state with the query result or error message.
    """

    if not state.query:
        return {"query_result": [{"error": "Empty query"}]}

    db = Memgraph(host="127.0.0.1", port=7687)
    try:
        query_result = list(db.execute_and_fetch(state.query))
    except Exception as e:
        logger.error(f"{str(e)}")
        query_result = str(f"Memgraph returned the exception: {e}")

    try:
        formatted = json.dumps(query_result, indent=4, ensure_ascii=False)
    except Exception:
        formatted = str(query_result)

    logger.info(f"🔄 Executor:\n{formatted}")

    MAX_LINES = 40
    lines = formatted.splitlines()
    if len(lines) > MAX_LINES:
        lines = lines[:MAX_LINES] + ["...", "[Output truncated]"]
    display_text = "\n".join(lines)

    print(Panel(
        f"Query executor:\n{display_text}",
        title="🔄 Executor",
        title_align="center",
        expand=False
    ))

    return MyState(
        user_messages=state.user_messages, 
        query=state.query, 
        query_explanation=state.query_explanation, 
        query_result=str(query_result)
    )
