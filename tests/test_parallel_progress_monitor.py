import json
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from monitor_parallel_progress import repaint_text, render_monitor_text  # noqa: E402


class ParallelProgressMonitorTests(unittest.TestCase):
    def test_render_monitor_text_reads_shard_progress_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_dir = Path(temp_dir)
            shard_dir = log_dir / "shard_1"
            shard_dir.mkdir()
            (shard_dir / "progress.json").write_text(
                json.dumps(
                    {
                        "status": "running",
                        "started_at": 1000,
                        "updated_at": 1010,
                        "case_index": 1,
                        "total_cases": 6,
                        "question_index": 2,
                        "total_questions": 4,
                        "phase": "answering question",
                        "dataset": "company",
                        "workflow": "veri_cypher",
                        "llm_model": "openrouter:z-ai/glm-5.1",
                    }
                ),
                encoding="utf-8",
            )

            with patch("monitor_parallel_progress.time.time", return_value=1040):
                output = render_monitor_text(log_dir)

        self.assertIn("shard_1", output)
        self.assertIn("running", output)
        self.assertIn("1 of 6", output)
        self.assertIn("2 of 4", output)
        self.assertIn("answering question", output)
        self.assertIn("company / veri_cypher", output)
        self.assertIn("00:00:30 ago", output)

    def test_repaint_text_rewrites_previous_lines(self):
        stream = io.StringIO()
        with patch("monitor_parallel_progress.sys.stdout", stream):
            line_count = repaint_text("one\ntwo", previous_lines=0)
            next_line_count = repaint_text("three\nfour", previous_lines=line_count)

        self.assertEqual(line_count, 2)
        self.assertEqual(next_line_count, 2)
        self.assertIn("\x1b[2A", stream.getvalue())
        self.assertIn("\x1b[J", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
