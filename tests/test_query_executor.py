import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from graph.nodes.query_executor import run_memgraph_query  # noqa: E402
from graph.states.state import MyState  # noqa: E402
from utils.session import QASessionContext  # noqa: E402


class FakeMemgraph:
    rows = []

    def __init__(self, host, port):
        self.host = host
        self.port = port

    def execute_and_fetch(self, query):
        yield from self.rows


def activate_session(workflow: str):
    session = QASessionContext()
    session.activate()
    session.set("graph_workflow", workflow)
    session.set("memgraph_host", "localhost")
    session.set("memgraph_port", 7687)
    return session


class QueryExecutorTests(unittest.TestCase):
    def test_verified_workflow_returns_error_for_oversized_result(self):
        activate_session("veri_cypher")
        FakeMemgraph.rows = [{"n": index} for index in range(1001)]

        with patch("graph.nodes.query_executor.Memgraph", FakeMemgraph):
            state = asyncio.run(run_memgraph_query(MyState(query="MATCH (n) RETURN n")))

        self.assertEqual(len(state.query_result), 1)
        self.assertIn("error", state.query_result[0])
        self.assertIn("too large for verifier prompt", state.query_result[0]["error"])

    def test_single_llm_workflow_keeps_full_executor_result(self):
        activate_session("single_llm")
        FakeMemgraph.rows = [{"n": index} for index in range(1001)]

        with patch("graph.nodes.query_executor.Memgraph", FakeMemgraph):
            state = asyncio.run(run_memgraph_query(MyState(query="MATCH (n) RETURN n")))

        self.assertEqual(len(state.query_result), 1001)
        self.assertEqual(state.query_result[-1], {"n": 1000})


if __name__ == "__main__":
    unittest.main()
