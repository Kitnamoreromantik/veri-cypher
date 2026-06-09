import sys
import tempfile
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from experiment_config import load_experiment_config  # noqa: E402


class ExperimentConfigTests(unittest.TestCase):
    def test_extends_deep_merges_mappings_and_replaces_lists(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base_path = root / "base.yaml"
            child_dir = root / "parallel"
            child_dir.mkdir()
            child_path = child_dir / "shard.yaml"

            base_path.write_text(
                """
experiment:
  name: base
  output_root: out
runtime:
  debug_mode: false
  max_query_generation_attempts: 3
  max_llm_api_error_retries: 5
  llm_request_timeout_seconds: 20
memgraph:
  host: 127.0.0.1
  port: 7687
  container_name: memgraph-base
  image: memgraph/memgraph-mage:3.3
  docker_ports:
    - "7687:7687"
    - "7444:7444"
  query_modules_dir: /usr/lib/memgraph/query_modules
  import_procedure: import_util.json
  docker_start_timeout_seconds: 120
  docker_start_poll_seconds: 2
  startup_timeout_seconds: 60
  startup_poll_seconds: 2
axes:
  workflows:
    - single_llm
  llms:
    - openrouter:test/model-a
  datasets:
    - company
    - movie
prompts:
  query_generator_system: query_generator_system.txt
  query_evaluator_system: query_evaluator_system.txt
  query_evaluator_user: query_evaluator_user.txt
  query_interpreter_system: query_interpreter_system.txt
  query_extractor_system: query_extractor_system.txt
  query_extractor_user: query_extractor_user.txt
  fix_instructor_system: fix_instructor_system.txt
  fix_instructor_user: fix_instructor_user.txt
  instructions_aggregator_system: instructions_aggregator_system.txt
  instructions_aggregator_user: instructions_aggregator_user.txt
datasets:
  company:
    input_path: company.json
    graph_data_path: company_graph.json
    nodes_schema_path: company_nodes.txt
    relationships_schema_path: company_relationships.txt
  movie:
    input_path: movie.json
    graph_data_path: movie_graph.json
    nodes_schema_path: movie_nodes.txt
    relationships_schema_path: movie_relationships.txt
""".strip(),
                encoding="utf-8",
            )
            child_path.write_text(
                """
extends: ../base.yaml
experiment:
  name: shard
memgraph:
  port: 7688
  container_name: memgraph-shard
  docker_ports:
    - "7688:7687"
  start_lab_ui: false
axes:
  datasets:
    - company
""".strip(),
                encoding="utf-8",
            )

            config = load_experiment_config(child_path)

        self.assertEqual(config.name, "shard")
        self.assertEqual(config.output_root, "out")
        self.assertEqual(config.llms, ("openrouter:test/model-a",))
        self.assertEqual(config.dataset_axis, ("company",))
        self.assertIn("movie", config.datasets)
        self.assertEqual(config.runtime.memgraph.image, "memgraph/memgraph-mage:3.3")
        self.assertEqual(config.runtime.memgraph.port, 7688)
        self.assertEqual(config.runtime.memgraph.container_name, "memgraph-shard")
        self.assertEqual(config.runtime.memgraph.docker_ports, ("7688:7687",))
        self.assertFalse(config.runtime.memgraph.start_lab_ui)


if __name__ == "__main__":
    unittest.main()
