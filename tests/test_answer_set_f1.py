import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from app.metrics.answer_set_f1.metric import (
    answer_set_f1_norm,
    answer_set_f1_result,
    answer_value_set,
)
from app.metrics.answer_set_f1.run_metric import evaluate_result_file


class AnswerSetF1MetricTests(unittest.TestCase):
    def test_array_cell_matches_flattened_gold_answer_set(self):
        result = answer_set_f1_result(
            expected_answer=[["Iran"], ["United States of America"]],
            predicted_answer=[
                {"country_of_citizenship": ["Iran", "United States of America"]}
            ],
        )

        self.assertEqual(result.answer_set_precision_norm, 1.0)
        self.assertEqual(result.answer_set_recall_norm, 1.0)
        self.assertEqual(result.answer_set_f1_norm, 1.0)
        self.assertEqual(result.expected_value_count, 2)
        self.assertEqual(result.predicted_value_count, 2)
        self.assertEqual(result.matched_value_count, 2)

    def test_extra_null_penalizes_precision_but_not_recall(self):
        result = answer_set_f1_result(
            expected_answer=[["Saudi Arabia"], ["United Kingdom"]],
            predicted_answer=[
                {"country": ["Saudi Arabia"]},
                {"country": None},
                {"country": ["United Kingdom"]},
            ],
        )

        self.assertEqual(result.answer_set_precision_norm, 2 / 3)
        self.assertEqual(result.answer_set_recall_norm, 1.0)
        self.assertEqual(result.answer_set_f1_norm, 0.8)

    def test_public_score_function_returns_f1(self):
        self.assertEqual(
            answer_set_f1_norm(
                expected_answer=[["A"], ["B"]],
                predicted_answer=[{"values": ["A", "B"]}],
            ),
            1.0,
        )

    def test_answer_values_are_deduplicated(self):
        values = answer_value_set([{"x": ["A", "A"]}, {"x": "A"}])

        self.assertEqual(values, ["A"])

    def test_executor_error_scores_zero_with_predicted_error(self):
        error = "Memgraph returned the exception: syntax error"

        result = answer_set_f1_result(
            expected_answer=[["A"]],
            predicted_answer=[{"error": error}],
        )

        self.assertEqual(result.answer_set_f1_norm, 0.0)
        self.assertEqual(result.predicted_error, error)
        self.assertEqual(result.expected_value_count, 1)


class AnswerSetF1RunMetricTests(unittest.TestCase):
    def test_evaluate_result_file_writes_summary_and_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_path = root / "company_answers_single_llm_model_20260616.json"
            source_path.write_text(
                json.dumps(
                    [
                        {
                            "question": "q",
                            "expected_answer": [["Iran"], ["United States"]],
                            "predicted_answer": [
                                {"country": ["Iran", "United States"]}
                            ],
                            "expected_code": "RETURN prop",
                            "predicted_code": "RETURN n.country",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            dataset_path = root / "company.json"
            dataset_path.write_text(
                json.dumps(
                    [
                        {
                            "question": "q",
                            "from_template": {
                                "match_category": "basic_(n)",
                                "return_pattern_id": "n_prop_array_distinct",
                            },
                        }
                    ]
                ),
                encoding="utf-8",
            )
            output_path = (
                root / "company_answers_single_llm_model_20260616_answer_set_f1.json"
            )
            case = SimpleNamespace(
                dataset=SimpleNamespace(name="company", input_path=str(dataset_path)),
                graph=SimpleNamespace(name="company"),
                workflow="single_llm",
                llm_model="openrouter:test/model",
            )

            evaluate_result_file(
                source_path=source_path,
                output_path=output_path,
                case=case,
                config_path=root / "config.yaml",
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["metric"], "answer_set_f1")
        self.assertEqual(payload["mean_answer_set_f1_norm"], 1.0)
        self.assertEqual(payload["results"][0]["answer_set_f1_norm"], 1.0)
        self.assertEqual(
            payload["results"][0]["from_template"]["return_pattern_id"],
            "n_prop_array_distinct",
        )


if __name__ == "__main__":
    unittest.main()
