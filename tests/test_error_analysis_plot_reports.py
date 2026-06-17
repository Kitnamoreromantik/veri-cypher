import json
import tempfile
from pathlib import Path
import unittest

from app.error_analysis.plot_reports import (
    discover_report_paths,
    latest_rows_by_llm_workflow_graph,
    load_report,
    write_llm_comparison_pngs,
)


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

    def test_combined_plot_rows_are_split_by_llm_and_graph(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            report_path = root / "error_analysis_sample.json"
            report_path.write_text(
                json.dumps(
                    {
                        "report_id": "error_analysis_single_llm_model-a_20260604_020235",
                        "summary": [],
                        "examples": [
                            {
                                "graph": "company",
                                "workflow": "single_llm",
                                "llm_model": "provider/model-a",
                                "correct": False,
                                "labels": ["Syntax Error"],
                            },
                            {
                                "graph": "company",
                                "workflow": "single_llm",
                                "llm_model": "provider/model-a",
                                "correct": True,
                                "labels": [],
                            },
                            {
                                "graph": "flight_accident",
                                "workflow": "veri_cypher",
                                "llm_model": "provider/model-b",
                                "correct": False,
                                "labels": ["Reversed Direction"],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = load_report(report_path)
            written = write_llm_comparison_pngs(
                rows=list(report.graph_rows),
                out_dir=root / "plots",
                comparison_name="error_analysis_comparison.png",
                title="Errors",
            )
            png_headers = [path.read_bytes()[:8] for path in written]

        self.assertEqual(len(report.graph_rows), 2)
        company_row = next(row for row in report.graph_rows if row.graph == "company")
        self.assertEqual(company_row.counts["Syntax Error"], 1)
        self.assertEqual(len(written), 2)
        self.assertEqual(
            sorted(path.name for path in written),
            [
                "error_analysis_comparison_provider-model-a.png",
                "error_analysis_comparison_provider-model-b.png",
            ],
        )
        self.assertEqual(png_headers, [b"\x89PNG\r\n\x1a\n"] * 2)

    def test_latest_rows_keep_one_bar_per_llm_workflow_graph(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            old_report_path = root / "error_analysis_single_llm_model-a_20260604_020235.json"
            new_report_path = root / "error_analysis_single_llm_model-a_20260604_023836.json"
            old_report_path.write_text(
                json.dumps(
                    {
                        "report_id": old_report_path.stem,
                        "summary": [],
                        "examples": [
                            {
                                "graph": "company",
                                "workflow": "single_llm",
                                "llm_model": "provider/model-a",
                                "correct": False,
                                "labels": ["Syntax Error"],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            new_report_path.write_text(
                json.dumps(
                    {
                        "report_id": new_report_path.stem,
                        "summary": [],
                        "examples": [
                            {
                                "graph": "company",
                                "workflow": "single_llm",
                                "llm_model": "provider/model-a",
                                "correct": False,
                                "labels": ["Reversed Direction"],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            rows = [
                row
                for path in (old_report_path, new_report_path)
                for row in load_report(path).graph_rows
            ]

        latest_rows = latest_rows_by_llm_workflow_graph(rows)

        self.assertEqual(len(latest_rows), 1)
        self.assertEqual(latest_rows[0].report_id, new_report_path.stem)
        self.assertEqual(latest_rows[0].counts["Reversed Direction"], 1)


if __name__ == "__main__":
    unittest.main()
