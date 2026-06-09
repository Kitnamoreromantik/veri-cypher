import json
import sys
import tempfile
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from error_analysis.io import discover_result_paths  # noqa: E402


class ErrorAnalysisIOTests(unittest.TestCase):
    def test_abort_markers_are_not_discovered_as_raw_results(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            result_path = root / "dataset" / "answers_20260607_010000.json"
            abort_path = (
                root
                / "dataset"
                / "_abort_markers"
                / "ABORTED_answers_20260607_010000.json"
            )
            result_path.parent.mkdir(parents=True)
            abort_path.parent.mkdir(parents=True)
            result_path.write_text(json.dumps([]), encoding="utf-8")
            abort_path.write_text(
                json.dumps({"status": "EXPERIMENT_ABORTED"}),
                encoding="utf-8",
            )

            paths = discover_result_paths([str(root)])

        self.assertEqual(paths, [result_path])

    def test_metric_plot_json_artifacts_are_not_discovered_as_raw_results(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            result_path = root / "dataset" / "answers_20260607_010000.json"
            plot_artifact_path = (
                root
                / "metric_plots"
                / "metrics_by_template_and_patterns"
                / "answer_cell_f1_norm"
                / "answer_cell_f1_norm_basic_match_patterns.json"
            )
            result_path.parent.mkdir(parents=True)
            plot_artifact_path.parent.mkdir(parents=True)
            result_path.write_text(json.dumps([]), encoding="utf-8")
            plot_artifact_path.write_text(json.dumps({"rows": []}), encoding="utf-8")

            paths = discover_result_paths([str(root)])

        self.assertEqual(paths, [result_path])


if __name__ == "__main__":
    unittest.main()
