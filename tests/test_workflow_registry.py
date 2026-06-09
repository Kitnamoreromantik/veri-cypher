import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from experiment_config import GraphConfig, PromptPaths  # noqa: E402
from graph import GRAPH_INITIALIZERS, get_graph_initializer  # noqa: E402
from llm.registry import build_llm_nodes  # noqa: E402


class WorkflowRegistryTests(unittest.TestCase):
    def test_no_entity_check_ablation_is_selectable(self):
        initializer = get_graph_initializer("veri_cypher_no_entity_check")

        self.assertIs(initializer, GRAPH_INITIALIZERS["veri_cypher_no_entity_check"])

    def test_no_entity_check_ablation_uses_only_generator_and_critic(self):
        llm_nodes = build_llm_nodes(
            graph=GraphConfig(
                name="test",
                graph_data_path="graph.json",
                nodes_schema_path="nodes.txt",
                relationships_schema_path="relationships.txt",
            ),
            prompts=PromptPaths(
                query_generator_system="query_generator_system.txt",
                query_evaluator_system="query_evaluator_system.txt",
                query_evaluator_user="query_evaluator_user.txt",
                query_interpreter_system="query_interpreter_system.txt",
                query_extractor_system="query_extractor_system.txt",
                query_extractor_user="query_extractor_user.txt",
                fix_instructor_system="fix_instructor_system.txt",
                fix_instructor_user="fix_instructor_user.txt",
                instructions_aggregator_system="instructions_aggregator_system.txt",
                instructions_aggregator_user="instructions_aggregator_user.txt",
            ),
            default_model="openrouter:test/model",
            workflow="veri_cypher_no_entity_check",
        )

        self.assertEqual(
            [node.model_key for node in llm_nodes.all],
            ["query_gen_model", "query_eval_model"],
        )
