import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from metrics.executable.run_metric import evaluate_result_file  # noqa: E402


class ExplodingRunner:
    def __init__(self):
        self.calls = 0

    def run_query(self, _query, timeout=None):
        del timeout
        self.calls += 1
        raise AssertionError("Saved-answer mode must not execute Cypher.")


class ExecutableRunMetricTests(unittest.TestCase):
    def test_saved_answer_mode_writes_executable_without_memgraph(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ground_truth_path = root / "gt.json"
            source_path = root / "answers_20260614_120000.json"
            output_path = root / "answers_20260614_120000_executable.json"
            config_path = root / "config.yaml"
            ground_truth_path.write_text(
                json.dumps(
                    [
                        {"from_template": {"match_category": "category_1"}},
                        {"from_template": {"match_category": "category_2"}},
                        {"from_template": {"match_category": "category_3"}},
                    ]
                ),
                encoding="utf-8",
            )
            source_path.write_text(
                json.dumps(
                    [
                        {
                            "question": "q1",
                            "expected_code": "MATCH (n) RETURN n",
                            "predicted_code": "MATCH (n) RETURN n",
                            "predicted_answer": [],
                        },
                        {
                            "question": "q2",
                            "expected_code": "MATCH (n) RETURN n",
                            "predicted_code": "MATCH (n) RETURN n",
                            "predicted_answer": [
                                {
                                    "error": (
                                        "Memgraph returned the exception: syntax error"
                                    )
                                }
                            ],
                        },
                        {
                            "question": "q3",
                            "expected_code": "MATCH (n) RETURN n",
                            "predicted_code": None,
                            "predicted_answer": [{"n": 1}],
                        },
                    ]
                ),
                encoding="utf-8",
            )
            case = SimpleNamespace(
                dataset=SimpleNamespace(
                    input_path=str(ground_truth_path),
                    name="geography",
                ),
                graph=SimpleNamespace(name="geography"),
                workflow="single_llm",
                llm_model="openrouter:test/model",
            )
            runner = ExplodingRunner()

            evaluate_result_file(
                source_path=source_path,
                output_path=output_path,
                case=case,
                config_path=config_path,
                runner=runner,
                timeout=120,
                from_saved_answers=True,
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(runner.calls, 0)
        self.assertEqual(payload["metric"], "executable")
        self.assertEqual(payload["metric_version"], 2)
        self.assertEqual(payload["calculation_mode"], "saved_answers")
        self.assertTrue(payload["from_saved_answers"])
        self.assertEqual(payload["num_examples"], 3)
        self.assertEqual(payload["mean_executable"], 1 / 3)
        self.assertEqual(payload["results"][0]["executable"], 1.0)
        self.assertEqual(payload["results"][0]["pred_seconds"], 0.0)
        self.assertIsNone(payload["results"][0]["pred_error"])
        self.assertEqual(
            payload["results"][0]["from_template"],
            {"match_category": "category_1"},
        )
        self.assertEqual(payload["results"][1]["executable"], 0.0)
        self.assertEqual(
            payload["results"][1]["pred_error"],
            "Memgraph returned the exception: syntax error",
        )
        self.assertEqual(payload["results"][2]["executable"], 0.0)
        self.assertEqual(
            payload["results"][2]["pred_error"],
            "Missing predicted Cypher",
        )

    def test_cypher_execution_mode_requires_runner(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ground_truth_path = root / "gt.json"
            source_path = root / "answers_20260614_120000.json"
            output_path = root / "answers_20260614_120000_executable.json"
            ground_truth_path.write_text("[]", encoding="utf-8")
            source_path.write_text(
                json.dumps(
                    [
                        {
                            "question": "q1",
                            "expected_code": "MATCH (n) RETURN n",
                            "predicted_code": "MATCH (n) RETURN n",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            case = SimpleNamespace(
                dataset=SimpleNamespace(
                    input_path=str(ground_truth_path),
                    name="geography",
                ),
                graph=SimpleNamespace(name="geography"),
                workflow="single_llm",
                llm_model="openrouter:test/model",
            )

            with self.assertRaisesRegex(ValueError, "Memgraph query runner"):
                evaluate_result_file(
                    source_path=source_path,
                    output_path=output_path,
                    case=case,
                    config_path=root / "config.yaml",
                    runner=None,
                    timeout=120,
                )


if __name__ == "__main__":
    unittest.main()
