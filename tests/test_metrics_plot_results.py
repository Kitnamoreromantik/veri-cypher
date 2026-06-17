import json
import tempfile
from pathlib import Path
import unittest

from app.metrics.plot_results import (
    aggregate_observations,
    discover_metric_paths,
    load_observations,
    write_comparison_plot_tree,
    write_radar_png,
)


class MetricsPlotResultsTests(unittest.TestCase):
    def test_discover_load_and_aggregate_metric_results_by_graph(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.write_metric(
                root / "company" / "run1_execution_accuracy.json",
                {
                    "metric": "execution_accuracy",
                    "graph": "company",
                    "llm_model": "openrouter:test/model-a",
                    "num_examples": 10,
                    "mean_execution_accuracy": 0.5,
                    "results": [],
                },
            )
            self.write_metric(
                root / "company" / "run2_execution_accuracy.json",
                {
                    "metric": "execution_accuracy",
                    "graph": "company",
                    "llm_model": "openrouter:test/model-a",
                    "num_examples": 30,
                    "mean_execution_accuracy": 1.0,
                    "results": [],
                },
            )
            self.write_metric(
                root / "art" / "run1_execution_accuracy.json",
                {
                    "metric": "execution_accuracy",
                    "graph": "art",
                    "llm_model": "openrouter:test/model-a",
                    "num_examples": 10,
                    "mean_execution_accuracy": 0.25,
                    "results": [],
                },
            )

            paths = discover_metric_paths([str(root)])
            observations = load_observations(
                paths,
                series_key="llm",
                selected_metric_ids=set(),
            )
            charts = aggregate_observations(observations)

        chart = charts[0]
        self.assertEqual(chart.metric_id, "execution_accuracy")
        self.assertEqual(chart.graphs, ("art", "company"))
        self.assertEqual(chart.series, ("model-a",))
        self.assertEqual(chart.values[("model-a", "art")], 0.25)
        self.assertEqual(chart.values[("model-a", "company")], 0.875)
        self.assertEqual(chart.counts[("model-a", "company")], 2)
        self.assertEqual(observations[0].llm, "model-a")

    def test_answer_denotation_emits_separate_metric_charts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "company" / "run_answer_denotation.json"
            self.write_metric(
                path,
                {
                    "metric": "answer_denotation",
                    "graph": "company",
                    "llm_model": "openrouter:test/model-a",
                    "num_examples": 10,
                    "mean_answer_exact_match_norm": 0.1,
                    "mean_answer_cell_f1_norm": 0.2,
                    "mean_answer_row_f1_norm": 0.3,
                    "results": [],
                },
            )

            observations = load_observations(
                [path],
                series_key="llm",
                selected_metric_ids=set(),
            )
            charts = aggregate_observations(observations)

        self.assertEqual(
            [chart.metric_id for chart in charts],
            [
                "answer_exact_match_norm",
                "answer_cell_f1_norm",
                "answer_row_f1_norm",
            ],
        )

    def test_answer_set_f1_is_loaded_as_own_metric_chart(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "company" / "run_answer_set_f1.json"
            self.write_metric(
                path,
                {
                    "metric": "answer_set_f1",
                    "graph": "company",
                    "llm_model": "openrouter:test/model-a",
                    "num_examples": 10,
                    "mean_answer_set_f1_norm": 0.9,
                    "results": [],
                },
            )

            observations = load_observations(
                discover_metric_paths([str(root)]),
                series_key="llm",
                selected_metric_ids=set(),
            )
            charts = aggregate_observations(observations)

        self.assertEqual([chart.metric_id for chart in charts], ["answer_set_f1_norm"])
        self.assertEqual(charts[0].title, "Answer Set F1")
        self.assertEqual(charts[0].values[("model-a", "company")], 0.9)

    def test_radar_writer_outputs_png(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "plot.png"
            chart = aggregate_observations(
                [
                    self.observation(
                        "execution_accuracy", "Execution Accuracy", "Art", "m1", 0.8
                    ),
                    self.observation(
                        "execution_accuracy", "Execution Accuracy", "Company", "m1", 0.6
                    ),
                    self.observation(
                        "execution_accuracy", "Execution Accuracy", "Art", "m2", 0.4
                    ),
                    self.observation(
                        "execution_accuracy", "Execution Accuracy", "Company", "m2", 0.7
                    ),
                ]
            )[0]

            write_radar_png(
                chart=chart,
                output_path=output_path,
                title_prefix="",
                max_value=1.0,
            )

            png_header = output_path.read_bytes()[:8]

        self.assertEqual(png_header, b"\x89PNG\r\n\x1a\n")

    def test_default_comparison_tree_writes_llm_and_workflow_sets(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.write_metric(
                root / "company" / "single_model_a_execution_accuracy.json",
                {
                    "metric": "execution_accuracy",
                    "graph": "company",
                    "workflow": "single_llm",
                    "llm_model": "openrouter:test/model-a",
                    "num_examples": 10,
                    "mean_execution_accuracy": 0.5,
                    "results": [],
                },
            )
            self.write_metric(
                root / "art" / "veri_model_a_execution_accuracy.json",
                {
                    "metric": "execution_accuracy",
                    "graph": "art",
                    "workflow": "veri_cypher",
                    "llm_model": "openrouter:test/model-a",
                    "num_examples": 10,
                    "mean_execution_accuracy": 0.8,
                    "results": [],
                },
            )
            self.write_metric(
                root / "company" / "single_model_b_execution_accuracy.json",
                {
                    "metric": "execution_accuracy",
                    "graph": "company",
                    "workflow": "single_llm",
                    "llm_model": "openrouter:test/model-b",
                    "num_examples": 10,
                    "mean_execution_accuracy": 0.7,
                    "results": [],
                },
            )

            out_dir = root / "metric_plots"
            written = write_comparison_plot_tree(
                metric_paths=discover_metric_paths([str(root)]),
                out_dir=out_dir,
                selected_metric_ids=set(),
                title_prefix="",
                max_value=1.0,
            )

            by_llm = out_dir / "llm" / "model-a" / "execution_accuracy_by_graph.png"
            by_workflow = (
                out_dir / "workflow" / "single_llm" / "execution_accuracy_by_graph.png"
            )
            self.assertIn(by_llm, written)
            self.assertIn(by_workflow, written)
            self.assertTrue(by_llm.is_file())
            self.assertTrue(by_workflow.is_file())
            self.assertEqual(by_llm.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(by_workflow.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_two_graph_radar_outputs_png(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "plot.png"
            chart = aggregate_observations(
                [
                    self.observation(
                        "answer_row_f1_norm",
                        "Answer Row F1",
                        "Company",
                        "m1",
                        0.55,
                    ),
                    self.observation(
                        "answer_row_f1_norm",
                        "Answer Row F1",
                        "Flight Accident",
                        "m1",
                        0.8,
                    ),
                ]
            )[0]

            write_radar_png(
                chart=chart,
                output_path=output_path,
                title_prefix="",
                max_value=1.0,
            )

            png_header = output_path.read_bytes()[:8]

        self.assertEqual(png_header, b"\x89PNG\r\n\x1a\n")

    @staticmethod
    def write_metric(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    @staticmethod
    def observation(metric_id, title, graph, series, value):
        from app.metrics.plot_results import MetricObservation

        return MetricObservation(
            metric_id=metric_id,
            title=title,
            graph=graph,
            series=series,
            value=value,
            weight=1,
            path=Path("metric.json"),
        )


if __name__ == "__main__":
    unittest.main()
