import json
import tempfile
from pathlib import Path
import unittest

from app.error_analysis.plot_reports import discover_report_paths


class ErrorAnalysisPlotReportsTests(unittest.TestCase):
    def test_discovers_single_default_error_distribution_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            report_path = root / "error_distribution_report.json"
            unrelated_path = root / "other.json"
            report_path.write_text(json.dumps({"summary": []}), encoding="utf-8")
            unrelated_path.write_text(json.dumps({"summary": []}), encoding="utf-8")

            paths = discover_report_paths([str(root)])

        self.assertEqual(paths, [report_path])


if __name__ == "__main__":
    unittest.main()
