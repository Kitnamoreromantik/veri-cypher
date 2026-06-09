import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from utils.resume import resolve_resume_state  # noqa: E402


class ResumeStateTests(unittest.TestCase):
    def test_resume_uses_newest_matching_prefix_result(self):
        qa_data = [
            {"question": "q1"},
            {"question": "q2"},
            {"question": "q3"},
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            template = Path(temp_dir) / "answers.json"
            older = template.with_name("answers_20260607_010000.json")
            newer = template.with_name("answers_20260607_020000.json")
            older.write_text(
                json.dumps([{"question": "q1", "predicted_answer": "a1"}]),
                encoding="utf-8",
            )
            newer.write_text(
                json.dumps(
                    [
                        {"question": "q1", "predicted_answer": "a1"},
                        {"question": "q2", "predicted_answer": "a2"},
                    ]
                ),
                encoding="utf-8",
            )
            time.sleep(0.01)
            newer.touch()

            state = resolve_resume_state(template, qa_data, resume=True)

        self.assertEqual(state.output_path, newer)
        self.assertEqual(state.resumed_from, newer)
        self.assertEqual(len(state.rows), 2)

    def test_resume_ignores_mismatched_result_files(self):
        qa_data = [{"question": "q1"}, {"question": "q2"}]
        with tempfile.TemporaryDirectory() as temp_dir:
            template = Path(temp_dir) / "answers.json"
            mismatch = template.with_name("answers_20260607_010000.json")
            mismatch.write_text(
                json.dumps([{"question": "different"}]),
                encoding="utf-8",
            )

            state = resolve_resume_state(template, qa_data, resume=True)

        self.assertIsNone(state.resumed_from)
        self.assertEqual(state.rows, [])
        self.assertNotEqual(state.output_path, mismatch)

    def test_resume_ignores_sidecars_and_abort_markers(self):
        qa_data = [{"question": "q1"}]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            template = root / "answers.json"
            metric = root / "answers_20260607_010000_execution_accuracy.json"
            abort = root / "_abort_markers" / "ABORTED_answers_20260607_010000.json"
            abort.parent.mkdir()
            metric.write_text(
                json.dumps([{"question": "q1"}]),
                encoding="utf-8",
            )
            abort.write_text(
                json.dumps({"status": "EXPERIMENT_ABORTED"}),
                encoding="utf-8",
            )

            state = resolve_resume_state(template, qa_data, resume=True)

        self.assertIsNone(state.resumed_from)
        self.assertEqual(state.rows, [])


if __name__ == "__main__":
    unittest.main()
