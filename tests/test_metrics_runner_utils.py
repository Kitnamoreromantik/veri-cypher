import json
import tempfile
from pathlib import Path
import unittest

from app.metrics.runner_utils import get_from_template, load_ground_truth_examples


class MetricsRunnerTemplateMetadataTests(unittest.TestCase):
    def test_get_from_template_prefers_experiment_result_value(self):
        source_template = {"match_category": "source"}
        ground_truth_template = {"match_category": "ground_truth"}

        result = get_from_template(
            {"from_template": source_template},
            [{"from_template": ground_truth_template}],
            0,
        )

        self.assertEqual(result, source_template)

    def test_get_from_template_falls_back_to_ground_truth_by_index(self):
        ground_truth_template = {
            "match_category": "special_three-node-groupby",
            "match_cypher": "MATCH (n)<-[r0]-(m0)-[r1]->(m1<name>)",
            "return_pattern_id": "n_m0_group_by_count",
            "return_cypher": (
                "${match_cypher} WITH n, count(DISTINCT m0) AS num "
                "RETURN n.name, num"
            ),
        }

        result = get_from_template(
            {"question": "q"},
            [{"from_template": ground_truth_template}],
            0,
        )

        self.assertEqual(result, ground_truth_template)

    def test_load_ground_truth_examples_uses_repo_relative_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            input_path = Path("data/examples.json")
            full_path = repo_root / input_path
            full_path.parent.mkdir(parents=True)
            full_path.write_text(
                json.dumps([{"from_template": {"match_category": "basic"}}]),
                encoding="utf-8",
            )

            examples = load_ground_truth_examples(input_path, repo_root)

        self.assertEqual(examples[0]["from_template"]["match_category"], "basic")


if __name__ == "__main__":
    unittest.main()
