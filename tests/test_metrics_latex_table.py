import json
from pathlib import Path
import tempfile
import unittest

from app.metrics.latex_table.run import (
    build_metric_matrix,
    cleanup_output_dir,
    discover_metric_paths,
    load_experiment_summaries,
    render_standalone_latex_document,
    render_workflow_metric_table,
    selected_metric_specs,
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
        self.assertIn("\\multirow{2}{*}{\\textbf{Dataset}}", table)
        self.assertIn("\\multirow{2}{*}{\\textbf{Metric}}", table)
        self.assertIn("\\multicolumn{2}{c|}{\\textbf{Model A}}", table)
        self.assertIn("\\textbf{Single} & \\textbf{Agentic}", table)
        self.assertIn("company", table)
        self.assertIn("flight accident", table)
        self.assertIn("EA & 60.00\\% & 80.00\\%", table)
        self.assertIn("\\textbf{Average}", table)
        self.assertIn("\\label{table:workflow_metric_comparison}", table)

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
                ("company", "execution_accuracy", "openrouter:test/model-a", "single_llm")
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
        self.assertIn("\\usepackage{multirow}", document)
        self.assertIn("\\begin{document}", document)
        self.assertIn("\\begin{table*}[t]", document)
        self.assertIn("\\end{document}", document)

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
    def metric_payload(
        *,
        metric: str,
        experiment_result_id: str,
        dataset: str = "company",
        graph: str | None = None,
        workflow: str = "single_llm",
        llm_model: str = "openrouter:test/model-a",
        num_examples: int = 10,
        **values,
    ) -> dict:
        return {
            "metric": metric,
            "experiment_result_id": experiment_result_id,
            "source_result_path": f"experimental_results/test/{experiment_result_id}.json",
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

