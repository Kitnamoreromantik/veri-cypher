import json
from pathlib import Path
import tempfile
import unittest

from app.metrics.latex_table.run import (
    build_metric_matrix,
    build_table_rows,
    build_usage_matrix,
    cleanup_output_dir,
    discover_metric_paths,
    load_experiment_summaries,
    load_usage_summaries,
    render_latex_table,
    render_standalone_latex_document,
    render_workflow_usage_table,
    render_workflow_metric_table,
    selected_metric_specs,
    selected_usage_specs,
)


class MetricsLatexTableTests(unittest.TestCase):
    def test_renders_llm_workflow_metric_matrix_layout(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.write_metric(
                root / "company" / "run1_execution_accuracy.json",
                self.metric_payload(
                    metric="execution_accuracy",
                    experiment_result_id="company_answers_single_llm_model-a_20260604_010203",
                    workflow="single_llm",
                    llm_model="openrouter:test/model-a",
                    mean_execution_accuracy=0.6,
                ),
            )
            self.write_metric(
                root / "company" / "run2_execution_accuracy.json",
                self.metric_payload(
                    metric="execution_accuracy",
                    experiment_result_id="company_answers_veri_cypher_model-a_20260604_020304",
                    workflow="veri_cypher",
                    llm_model="openrouter:test/model-a",
                    mean_execution_accuracy=0.8,
                ),
            )
            self.write_metric(
                root / "flight_accident" / "run3_answer_denotation.json",
                self.metric_payload(
                    metric="answer_denotation",
                    experiment_result_id="flight_answers_single_llm_model-b_20260604_030405",
                    dataset="flight_accident",
                    workflow="single_llm",
                    llm_model="openrouter:test/model-b",
                    mean_answer_exact_match_norm=0.25,
                    mean_answer_cell_f1_norm=0.5,
                    mean_answer_row_f1_norm=0.75,
                ),
            )

            summaries = load_experiment_summaries(discover_metric_paths(root))
            metric_specs = selected_metric_specs(
                {"execution_accuracy", "answer_cell_f1_norm"}
            )
            table_data = build_metric_matrix(summaries, metric_specs=metric_specs)
            table = render_workflow_metric_table(
                table_data,
                metric_specs=metric_specs,
                caption="Metrics",
                label="table:workflow_metric_comparison",
                score_scale="percent",
            )

        self.assertIn("\\begin{table*}[t]", table)
        self.assertIn(
            "\\textbf{Graph} & \\textbf{Metric} & \\rule{0pt}{2.8ex}\\textbf{Single}",
            table,
        )
        self.assertNotIn("\\multirow{2}{*}[0.9ex]{\\textbf{Graph}}", table)
        self.assertIn("\\multicolumn{2}{c|}{\\textbf{Model A}}", table)
        self.assertIn("\\hhline{~~|--|--}", table)
        self.assertNotIn("\\noalign{\\vskip 2pt}", table)
        self.assertIn(
            "\\rule{0pt}{2.8ex}\\textbf{Single} & "
            "\\rule{0pt}{2.8ex}\\textbf{VeriCypher}",
            table,
        )
        self.assertIn("company", table)
        self.assertIn("\\shortstack{flight\\\\accident}", table)
        self.assertIn("EA & 60.00\\% & 80.00\\%", table)
        self.assertIn("\\textbf{Average}", table)
        self.assertIn("\\label{table:workflow_metric_comparison}", table)

    def test_matrix_renderer_skips_metric_rows_without_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.write_metric(
                root / "company" / "run1_execution_accuracy.json",
                self.metric_payload(
                    metric="execution_accuracy",
                    experiment_result_id="company_answers_single_llm_model-a_20260604_010203",
                    workflow="single_llm",
                    llm_model="openrouter:test/model-a",
                    mean_execution_accuracy=0.6,
                ),
            )

            summaries = load_experiment_summaries(discover_metric_paths(root))
            metric_specs = selected_metric_specs(
                {"execution_accuracy", "llm_answer_judge"}
            )
            table_data = build_metric_matrix(summaries, metric_specs=metric_specs)
            table = render_workflow_metric_table(
                table_data,
                metric_specs=metric_specs,
                caption="Metrics",
                label="table:workflow_metric_comparison",
                score_scale="percent",
            )

        self.assertIn("EA & 60.00\\%", table)
        self.assertNotIn("LLM Judge", table)

    def test_answer_set_f1_is_available_for_final_table(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.write_metric(
                root / "company" / "run1_answer_set_f1.json",
                self.metric_payload(
                    metric="answer_set_f1",
                    experiment_result_id="company_answers_single_llm_model-a_20260604_010203",
                    workflow="single_llm",
                    llm_model="openrouter:test/model-a",
                    mean_answer_set_f1_norm=0.9,
                ),
            )

            summaries = load_experiment_summaries(discover_metric_paths(root))
            metric_specs = selected_metric_specs({"answer_set_f1_norm"})
            table_data = build_metric_matrix(summaries, metric_specs=metric_specs)
            table = render_workflow_metric_table(
                table_data,
                metric_specs=metric_specs,
                caption="Metrics",
                label="table:workflow_metric_comparison",
                score_scale="percent",
            )

        self.assertIn("Set F1 & 90.00\\%", table)

    def test_matrix_header_renders_multiline_workflow_label(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.write_metric(
                root / "company" / "run1_execution_accuracy.json",
                self.metric_payload(
                    metric="execution_accuracy",
                    experiment_result_id="company_answers_no_entity_model-a_20260604_010203",
                    workflow="veri_cypher_no_entity_check",
                    llm_model="openrouter:test/model-a",
                    mean_execution_accuracy=0.6,
                ),
            )

            summaries = load_experiment_summaries(discover_metric_paths(root))
            metric_specs = selected_metric_specs({"execution_accuracy"})
            table_data = build_metric_matrix(summaries, metric_specs=metric_specs)
            table = render_workflow_metric_table(
                table_data,
                metric_specs=metric_specs,
                caption="Metrics",
                label="table:workflow_metric_comparison",
                score_scale="percent",
            )

        self.assertIn(
            "\\shortstack{\\rule{0pt}{2.8ex}\\textbf{VeriCypher}"
            "\\\\\\textbf{(no entity check)}}",
            table,
        )

    def test_row_renderer_skips_metric_columns_without_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.write_metric(
                root / "company" / "run1_execution_accuracy.json",
                self.metric_payload(
                    metric="execution_accuracy",
                    experiment_result_id="company_answers_single_llm_model-a_20260604_010203",
                    workflow="single_llm",
                    llm_model="openrouter:test/model-a",
                    mean_execution_accuracy=0.6,
                ),
            )

            summaries = load_experiment_summaries(discover_metric_paths(root))
            metric_specs = selected_metric_specs(
                {"execution_accuracy", "llm_answer_judge"}
            )
            rows = build_table_rows(
                summaries,
                group_by="workflow",
                selected_metric_ids={"execution_accuracy", "llm_answer_judge"},
                include_overall=False,
            )
            table = render_latex_table(
                rows,
                metric_specs=metric_specs,
                group_by="workflow",
                caption="Metrics",
                label="table:workflow_metric_comparison",
                score_scale="percent",
                bold_best=False,
            )

        self.assertIn("Graph & Workflow & Runs & N & EA", table)
        self.assertNotIn("LLM Judge", table)

    def test_matrix_aggregates_duplicate_runs_with_example_weights(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.write_metric(
                root / "company" / "run1_execution_accuracy.json",
                self.metric_payload(
                    metric="execution_accuracy",
                    experiment_result_id="company_answers_single_llm_model-a_20260604_010203",
                    workflow="single_llm",
                    llm_model="openrouter:test/model-a",
                    num_examples=10,
                    mean_execution_accuracy=0.0,
                ),
            )
            self.write_metric(
                root / "company" / "run2_execution_accuracy.json",
                self.metric_payload(
                    metric="execution_accuracy",
                    experiment_result_id="company_answers_single_llm_model-a_20260604_020304",
                    workflow="single_llm",
                    llm_model="openrouter:test/model-a",
                    num_examples=30,
                    mean_execution_accuracy=1.0,
                ),
            )

            summaries = load_experiment_summaries(discover_metric_paths(root))
            metric_specs = selected_metric_specs({"execution_accuracy"})
            table_data = build_metric_matrix(summaries, metric_specs=metric_specs)

        self.assertEqual(
            table_data.values[
                (
                    "company",
                    "execution_accuracy",
                    "openrouter:test/model-a",
                    "single_llm",
                )
            ],
            0.75,
        )
        self.assertEqual(
            table_data.averages[
                ("execution_accuracy", "openrouter:test/model-a", "single_llm")
            ],
            0.75,
        )

    def test_standalone_document_has_renderable_preamble(self):
        document = render_standalone_latex_document(
            "\\begin{table*}[t]\n\\centering\ncontent\n\\end{table*}\n"
        )

        self.assertIn("\\documentclass{article}", document)
        self.assertIn("\\usepackage{graphicx}", document)
        self.assertIn("\\usepackage{hhline}", document)
        self.assertIn("\\usepackage{multirow}", document)
        self.assertIn("\\begin{document}", document)
        self.assertIn("\\begin{table*}[t]", document)
        self.assertIn("\\end{document}", document)

    def test_usage_matrix_sums_llm_usage_from_source_results(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            result_path = (
                root
                / "company"
                / "company_answers_single_llm_model-a_20260604_010203.json"
            )
            self.write_result(
                result_path,
                [
                    {
                        "llm_usage": {
                            "llm_calls": 2,
                            "prompt_tokens": 100,
                            "completion_tokens": 20,
                            "total_tokens": 120,
                        }
                    },
                    {
                        "llm_usage": {
                            "llm_calls": 3,
                            "prompt_tokens": 200,
                            "completion_tokens": 30,
                            "total_tokens": 230,
                        }
                    },
                ],
            )
            self.write_metric(
                root
                / "company"
                / "company_answers_single_llm_model-a_20260604_010203_answer_set_f1.json",
                self.metric_payload(
                    metric="answer_set_f1",
                    experiment_result_id="company_answers_single_llm_model-a_20260604_010203",
                    llm_model="openrouter:test/model-a",
                    mean_answer_set_f1_norm=0.9,
                    source_result_path=str(result_path),
                ),
            )

            summaries = load_experiment_summaries(discover_metric_paths(root))
            usage_summaries = load_usage_summaries(root, summaries=summaries)
            usage_specs = selected_usage_specs({"llm_calls", "total_tokens"})
            table_data = build_usage_matrix(usage_summaries, usage_specs=usage_specs)
            table = render_workflow_usage_table(
                table_data,
                usage_specs=usage_specs,
                caption="Usage",
                label="table:usage",
            )

        self.assertEqual(
            table_data.values[
                ("company", "llm_calls", "openrouter:test/model-a", "single_llm")
            ],
            5,
        )
        self.assertEqual(
            table_data.averages[
                ("total_tokens", "openrouter:test/model-a", "single_llm")
            ],
            350,
        )
        self.assertIn("\\textbf{Graph} & \\textbf{Usage}", table)
        self.assertIn("Calls & 5", table)
        self.assertIn("Total Tok. & 350", table)
        self.assertIn("\\textbf{Total}", table)

    def test_output_cleanup_keeps_only_current_latex_and_pdf(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            tex_path = output_dir / "metrics_table.tex"
            pdf_path = output_dir / "metrics_table.pdf"
            tex_path.write_text("tex", encoding="utf-8")
            pdf_path.write_text("pdf", encoding="utf-8")
            (output_dir / "metrics_table.json").write_text("{}", encoding="utf-8")
            (output_dir / "metrics_table.log").write_text("log", encoding="utf-8")
            (output_dir / "old_table.pdf").write_text("old", encoding="utf-8")

            cleanup_output_dir(output_dir, keep_paths={tex_path, pdf_path})
            remaining = sorted(path.name for path in output_dir.iterdir())

        self.assertEqual(remaining, ["metrics_table.pdf", "metrics_table.tex"])

    @staticmethod
    def write_metric(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    @staticmethod
    def write_result(path: Path, payload: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    @staticmethod
    def metric_payload(
        *,
        metric: str,
        experiment_result_id: str,
        dataset: str = "company",
        graph: str | None = None,
        workflow: str = "single_llm",
        llm_model: str = "openrouter:test/model-a",
        num_examples: int = 10,
        source_result_path: str | None = None,
        **values,
    ) -> dict:
        return {
            "metric": metric,
            "experiment_result_id": experiment_result_id,
            "source_result_path": source_result_path
            or f"experimental_results/test/{experiment_result_id}.json",
            "dataset": dataset,
            "graph": graph or dataset,
            "workflow": workflow,
            "llm_model": llm_model,
            "num_examples": num_examples,
            **values,
            "results": [],
        }


if __name__ == "__main__":
    unittest.main()
