import asyncio
import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from graph.edges.router import route_query  # noqa: E402
from graph.routing import (  # noqa: E402
    ROUTE_REVISE_QUERY,
    ROUTE_VALIDATE_ENTITIES,
    infer_query_routing_decision,
)
from graph.states.state import MyState  # noqa: E402


class QueryRoutingTests(unittest.TestCase):
    def test_type_error_routes_to_direct_query_revision(self):
        result = infer_query_routing_decision(
            "Error or empty",
            [
                {
                    "error": (
                        "Memgraph returned the exception: 'contains' argument "
                        "at position 1 must be either 'null' or 'string'."
                    )
                }
            ],
            ROUTE_VALIDATE_ENTITIES,
        )

        self.assertEqual(result, ROUTE_REVISE_QUERY)

    def test_parser_error_routes_to_direct_query_revision(self):
        result = infer_query_routing_decision(
            "Error or empty",
            [
                {
                    "error": (
                        "Memgraph returned the exception: Error on line 1 "
                        "position 1. The underlying parsing error is mismatched input '{'"
                    )
                }
            ],
        )

        self.assertEqual(result, ROUTE_REVISE_QUERY)

    def test_oversized_result_error_routes_to_direct_query_revision(self):
        result = infer_query_routing_decision(
            "Error or empty",
            [
                {
                    "error": (
                        "Query result too large for verifier prompt: exceeded "
                        "1000 rows."
                    )
                }
            ],
        )

        self.assertEqual(result, ROUTE_REVISE_QUERY)

    def test_empty_result_defaults_to_entity_validation(self):
        result = infer_query_routing_decision("Error or empty", [])

        self.assertEqual(result, ROUTE_VALIDATE_ENTITIES)

    def test_router_uses_inferred_direct_revision_for_type_error(self):
        route = asyncio.run(
            route_query(
                MyState(
                    query_evaluation="Error or empty",
                    query_routing_decision=ROUTE_VALIDATE_ENTITIES,
                    query_result=[
                        {
                            "error": (
                                "Memgraph returned the exception: Comparison is "
                                "not defined for values of type list."
                            )
                        }
                    ],
                )
            )
        )

        self.assertEqual(route, ROUTE_REVISE_QUERY)
