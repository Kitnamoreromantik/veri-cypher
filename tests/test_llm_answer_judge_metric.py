import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from llm.output_schemas import Judge  # noqa: E402
from metrics.llm_answer_judge.metric import (  # noqa: E402
    llm_answer_judge_result,
)
from metrics.llm_answer_judge.run_metric import evaluate_result_file  # noqa: E402


class FakeJudgeModel:
    def __init__(self, score: int = 1, explanation: str = "Matches."):
        self.score = score
        self.explanation = explanation
        self.calls = 0

    async def ainvoke(self, _payload):
        self.calls += 1
        return Judge(score=self.score, explanation=self.explanation)


class LLMAnswerJudgeMetricTests(unittest.TestCase):
    def test_llm_answer_judge_result_uses_structured_judge_output(self):
        judge = FakeJudgeModel(score=1, explanation="The number and unit match.")

        result = asyncio.run(
            llm_answer_judge_result(
                judge_model=judge,
                question="What is the area?",
                expected_answer="The area is 12 sq m.",
                predicted_answer="12 square meters",
                predicted_code="MATCH (n) RETURN n.Area",
                max_retries=1,
                timeout_seconds=5,
            )
        )

        self.assertEqual(result.score, 1)
        self.assertEqual(result.explanation, "The number and unit match.")
        self.assertIsNone(result.judge_error)
        self.assertEqual(judge.calls, 1)

    def test_missing_prediction_scores_zero_without_calling_judge(self):
        judge = FakeJudgeModel()

        result = asyncio.run(
            llm_answer_judge_result(
                judge_model=judge,
                question="What is the address?",
                expected_answer="Westminster, London, UK",
                predicted_answer=None,
                max_retries=1,
                timeout_seconds=5,
            )
        )

        self.assertEqual(result.score, 0)
        self.assertEqual(result.explanation, "The prediction is missing.")
        self.assertEqual(judge.calls, 0)

    def test_evaluate_result_file_writes_scores_and_mean(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ground_truth_path = root / "gt.json"
            source_path = root / "answers_20260612_120000.json"
            output_path = root / "answers_20260612_120000_llm_answer_judge.json"
            config_path = root / "config.yaml"
            ground_truth_path.write_text(
                json.dumps(
                    [
                        {"from_template": {"match_category": "ifcbench_category_1"}},
                        {"from_template": {"match_category": "ifcbench_category_2"}},
                    ]
                ),
                encoding="utf-8",
            )
            source_path.write_text(
                json.dumps(
                    [
                        {
                            "question": "q1",
                            "expected_answer": "A",
                            "predicted_answer": "A",
                            "predicted_code": "MATCH (n) RETURN n",
                        },
                        {
                            "question": "q2",
                            "expected_answer": "B",
                            "predicted_answer": None,
                            "predicted_code": None,
                        },
                    ]
                ),
                encoding="utf-8",
            )
            case = SimpleNamespace(
                dataset=SimpleNamespace(
                    input_path=str(ground_truth_path),
                    name="ac20",
                ),
                graph=SimpleNamespace(name="ac20"),
                workflow="single_llm",
                llm_model="openrouter:test/model",
            )

            asyncio.run(
                evaluate_result_file(
                    source_path=source_path,
                    output_path=output_path,
                    case=case,
                    config_path=config_path,
                    judge_model=FakeJudgeModel(score=1),
                    judge_model_id="openrouter:test/judge",
                    max_retries=1,
                    timeout_seconds=5,
                )
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["metric"], "llm_answer_judge")
        self.assertEqual(payload["judge_model"], "openrouter:test/judge")
        self.assertEqual(payload["num_examples"], 2)
        self.assertEqual(payload["num_judged"], 2)
        self.assertEqual(payload["num_judge_errors"], 0)
        self.assertEqual(payload["mean_llm_judge_score"], 0.5)
        self.assertEqual(payload["llm_judge_accuracy_percent"], 50.0)
        self.assertEqual(payload["results"][0]["llm_judge_score"], 1)
        self.assertEqual(payload["results"][1]["llm_judge_score"], 0)
        self.assertEqual(
            payload["results"][0]["from_template"],
            {"match_category": "ifcbench_category_1"},
        )


if __name__ == "__main__":
    unittest.main()

