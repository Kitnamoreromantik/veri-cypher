import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from main import run_benchmark  # noqa: E402
from utils.code import LLMInvocationError  # noqa: E402
from utils.llm_usage import USAGE_SESSION_KEY, new_usage_tracker  # noqa: E402


class FakeSession:
    def __init__(self):
        self.store = {USAGE_SESSION_KEY: new_usage_tracker()}

    def get(self, key):
        return self.store.get(key)


class BenchmarkSkipTests(unittest.TestCase):
    def test_llm_invocation_error_skips_question_and_continues(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "politics.json"
            output_template = root / "results" / "answers.json"
            input_path.write_text(
                json.dumps(
                    [
                        {"question": "q1", "answer": [["expected 1"]]},
                        {"question": "q2", "answer": [["expected 2"]]},
                    ]
                ),
                encoding="utf-8",
            )

            async def fake_run_single_question(_graph, question, *_args, **_kwargs):
                if question == "q1":
                    raise LLMInvocationError(
                        node_name="Query generator",
                        attempts=2,
                        timeout_seconds=60,
                        last_error="LengthFinishReasonError: length limit was reached",
                        failure_kind="llm_completion_length_exceeded",
                    )
                return [["actual 2"]], "MATCH (n) RETURN n"

            with (
                patch("main.get_graph_initializer", return_value=lambda: object()),
                patch("main.initialize_session", return_value=FakeSession()),
                patch("main.run_single_question", side_effect=fake_run_single_question),
                patch("main.update_progress", lambda **_fields: None),
            ):
                asyncio.run(
                    run_benchmark(
                        str(input_path),
                        str(output_template),
                        "openrouter:qwen/qwen3-coder-next",
                        "single_llm",
                        graph=SimpleNamespace(name="politics"),
                        runtime=SimpleNamespace(
                            max_llm_api_error_retries=2,
                            max_query_generation_attempts=1,
                        ),
                        prompts=SimpleNamespace(),
                    )
                )

            result_files = sorted((root / "results").glob("answers_*.json"))
            self.assertEqual(len(result_files), 1)
            rows = json.loads(result_files[0].read_text(encoding="utf-8"))

            self.assertEqual(len(rows), 2)
            self.assertTrue(rows[0]["skipped"])
            self.assertEqual(rows[0]["skip_reason"], "llm_completion_length_exceeded")
            self.assertIsNone(rows[0]["predicted_answer"])
            self.assertIsNone(rows[0]["predicted_code"])
            self.assertEqual(rows[1]["predicted_answer"], [["actual 2"]])
            self.assertEqual(rows[1]["predicted_code"], "MATCH (n) RETURN n")

            aborted_path = (
                root
                / "results"
                / "_aborted_questions"
                / f"ABORTED_QUESTIONS_{result_files[0].stem}.json"
            )
            self.assertTrue(aborted_path.is_file())
            aborted_payload = json.loads(aborted_path.read_text(encoding="utf-8"))
            self.assertEqual(aborted_payload["skipped_questions"], 1)
            self.assertEqual(
                aborted_payload["aborted_questions"][0]["question_index"],
                1,
            )
            self.assertEqual(
                aborted_payload["aborted_questions"][0]["failure_kind"],
                "llm_completion_length_exceeded",
            )


if __name__ == "__main__":
    unittest.main()
