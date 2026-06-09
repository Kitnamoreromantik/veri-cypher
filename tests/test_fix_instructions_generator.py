import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from graph.nodes.fix_instructions_generator import has_validation_findings  # noqa: E402
from graph.states.state import MySubgraphState  # noqa: E402


class FixInstructionsGeneratorTests(unittest.TestCase):
    def test_relationship_only_validation_result_counts_as_finding(self):
        state = MySubgraphState(
            query="MATCH (n) RETURN n",
            node_labels_validation_res=None,
            node_props_validation_res=[],
            relationships_validation_res=[
                {
                    "Likely hallucinated relationship": "(:A)-[:BAD]->(:B)",
                    "Suggested relationships to use instead": [],
                }
            ],
        )

        self.assertTrue(has_validation_findings(state))

    def test_empty_validation_results_have_no_findings(self):
        state = MySubgraphState(
            query="MATCH (n) RETURN n",
            node_labels_validation_res=None,
            node_props_validation_res=[],
            relationships_validation_res=[],
        )

        self.assertFalse(has_validation_findings(state))
