import tempfile
from pathlib import Path
import unittest

from app.metrics.metrics_by_template_and_patterns.run import (
    OriginalExampleIndex,
    aggregate_chart_data,
    axis_label_font_size,
    build_axis_values,
    chart_from_json,
    chart_to_json,
    collect_observations,
    ensure_axis_label_map,
    ensure_method_label_map,
    method_name,
)


class TemplatePatternMetricPlotDataTests(unittest.TestCase):
    def test_build_axis_values_from_original_test_templates(self):
        examples = [
            self.example("basic_(n)", "n_name"),
            self.example("special_union", "n_union_name"),
            self.example("special_optional-match", "n_name"),
        ]

        axes = build_axis_values(examples)

        self.assertEqual(axes["basic_match_patterns"], ("basic_(n)",))
        self.assertEqual(
            axes["special_match_patterns"],
            ("special_optional-match", "special_union"),
        )
        self.assertEqual(axes["return_templates"], ("n_name", "n_union_name"))

    def test_original_index_can_match_metric_row_by_question_or_code(self):
        original = self.example("special_union", "n_union_name")
        original["nl_question"] = "Which names?"
        original["gold_cypher"] = "MATCH (n) RETURN n.name"
        index = OriginalExampleIndex([original])

        self.assertIs(index.find({"question": "Which names?"}), original)
        self.assertIs(
            index.find({"expected_code": "MATCH (n) RETURN n.name"}),
            original,
        )

    def test_aggregate_chart_data_keeps_all_axes_and_zero_fills_missing_values(self):
        examples = [
            self.example("basic_(n)", "n_name"),
            self.example("basic_(n)-(m0)", "n_prop"),
        ]
        axes = build_axis_values(examples)
        observations = [
            self.observation("execution_accuracy", "EA", "m1", "basic_match_patterns", "basic_(n)", 1.0),
            self.observation("execution_accuracy", "EA", "m1", "return_templates", "n_name", 1.0),
        ]

        charts = aggregate_chart_data(observations, axes)
        basic_chart = next(chart for chart in charts if chart.chart_id == "basic_match_patterns")
        return_chart = next(chart for chart in charts if chart.chart_id == "return_templates")

        self.assertEqual(basic_chart.axes, ("basic_(n)", "basic_(n)-(m0)"))
        self.assertEqual(basic_chart.values["m1"], (1.0, 0.0))
        self.assertEqual(return_chart.values["m1"], (1.0, 0.0))
        self.assertEqual(chart_to_json(basic_chart)["radial_scale"]["max"], 1.0)

    def test_chart_can_be_rebuilt_from_edited_json_title(self):
        examples = [self.example("special_union", "n_union_name")]
        axes = build_axis_values(examples)
        observations = [
            self.observation(
                "executable",
                "EX",
                "m1",
                "special_match_patterns",
                "special_union",
                1.0,
            )
        ]
        chart = aggregate_chart_data(observations, axes)[0]
        payload = chart_to_json(chart)
        payload["metric_title"] = "EX edited"

        rebuilt = chart_from_json(payload)

        self.assertEqual(rebuilt.metric_title, "EX edited")
        self.assertEqual(
            rebuilt.chart_title,
            "EX edited across special MATCH patterns",
        )

    def test_label_maps_are_created_and_preserve_manual_edits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            axes = {
                "basic_match_patterns": (),
                "special_match_patterns": ("special_union",),
                "return_templates": (),
            }
            first_axis_map = ensure_axis_label_map(output_dir, axes)
            axis_path = output_dir / "axis_label_map.json"
            axis_path.write_text(
                '{"special_union": "Union edited"}\n',
                encoding="utf-8",
            )

            second_axis_map = ensure_axis_label_map(output_dir, axes)
            chart = aggregate_chart_data(
                [
                    self.observation(
                        "executable",
                        "EX",
                        "single_llm",
                        "special_match_patterns",
                        "special_union",
                        1.0,
                    )
                ],
                axes,
            )[0]
            first_method_map = ensure_method_label_map(output_dir, [chart])
            method_path = output_dir / "method_label_map.json"
            method_path.write_text(
                '{"single_llm": "Single LLM edited"}\n',
                encoding="utf-8",
            )
            second_method_map = ensure_method_label_map(output_dir, [chart])

        self.assertIn("special_union", first_axis_map)
        self.assertEqual(second_axis_map["special_union"], "Union edited")
        self.assertEqual(first_method_map["single_llm"], "single_llm")
        self.assertEqual(second_method_map["single_llm"], "Single LLM edited")

    def test_axis_label_map_uses_app_default_mapping(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            axes = {
                "basic_match_patterns": ("basic_(n)-(m0)",),
                "special_match_patterns": (),
                "return_templates": (),
            }
            axis_map = ensure_axis_label_map(Path(temp_dir), axes)

        self.assertEqual(
            axis_map["basic_(n)-(m0)"],
            "$\\mathtt{(n)-(m0)}$",
        )

    def test_axis_label_map_refreshes_stale_generated_labels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            axis_path = output_dir / "axis_label_map.json"
            axis_path.write_text(
                '{"special_union": "union"}\n',
                encoding="utf-8",
            )
            axes = {
                "basic_match_patterns": (),
                "special_match_patterns": ("special_union",),
                "return_templates": (),
            }
            axis_map = ensure_axis_label_map(output_dir, axes)

        self.assertEqual(axis_map["special_union"], "Union")

    def test_method_name_can_use_workflow_for_colored_series(self):
        method = method_name(
            {
                "workflow": "veri_cypher",
                "llm_model": "openrouter:test/model-a",
            },
            Path("metric.json"),
            "workflow",
        )

        self.assertEqual(method, "veri_cypher")

    def test_axis_label_font_size_shrinks_for_cypher_snippets(self):
        self.assertEqual(axis_label_font_size(["Union", "Comparison"]), 12)
        self.assertEqual(
            axis_label_font_size(
                ["$\\mathtt{MATCH\\ (n)-[r0]->(m0<name>)}$"]
            ),
            10,
        )
        self.assertEqual(
            axis_label_font_size(
                ["$\\mathtt{MATCH\\ (n)-[r0]->(m0<name>),}$"]
            ),
            10,
        )

    def test_collect_observations_restores_template_from_configured_dataset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            metric_path = root / "run_execution_accuracy.json"
            metric_path.write_text(
                """
                {
                  "metric": "execution_accuracy",
                  "dataset": "company",
                  "graph": "company",
                  "workflow": "single_llm",
                  "llm_model": "openrouter:test/model-a",
                  "results": [
                    {
                      "example_index": 1,
                      "question": "q",
                      "execution_accuracy": 0.75
                    }
                  ]
                }
                """,
                encoding="utf-8",
            )
            dataset_path = root / "company.json"
            dataset_path.write_text(
                """
                [
                  {
                    "question": "q",
                    "from_template": {
                      "match_category": "special_union",
                      "return_pattern_id": "n_union_name"
                    }
                  }
                ]
                """,
                encoding="utf-8",
            )

            config = self.fake_config(dataset_path)
            observations = collect_observations(
                metric_paths=[metric_path],
                config=config,
                original_examples=[],
                selected_metric_ids=set(),
                series_key="llm",
            )

        self.assertEqual(len(observations), 2)
        self.assertEqual({observation.chart_id for observation in observations}, {"special_match_patterns", "return_templates"})
        self.assertEqual({observation.axis for observation in observations}, {"special_union", "n_union_name"})
        self.assertEqual(observations[0].value, 0.75)

    @staticmethod
    def example(match_category, return_pattern_id):
        return {
            "from_template": {
                "match_category": match_category,
                "return_pattern_id": return_pattern_id,
            }
        }

    @staticmethod
    def observation(metric_id, title, method, chart_id, axis, value):
        from app.metrics.metrics_by_template_and_patterns.run import RowObservation

        return RowObservation(
            metric_id=metric_id,
            metric_title=title,
            method=method,
            llm="test-model",
            workflow="test-workflow",
            chart_id=chart_id,
            axis=axis,
            value=value,
            metric_path="metric.json",
            example_index=1,
        )

    @staticmethod
    def fake_config(dataset_path):
        from app.experiment_config import (
            DatasetConfig,
            ExperimentConfig,
            MemgraphConfig,
            PromptPaths,
            RuntimeConfig,
        )

        memgraph = MemgraphConfig(
            host="127.0.0.1",
            port=7687,
            container_name="memgraph",
            image="memgraph",
            docker_ports=(),
            query_modules_dir="",
            import_procedure="",
            docker_start_timeout_seconds=1,
            docker_start_poll_seconds=1,
            startup_timeout_seconds=1,
            startup_poll_seconds=1,
        )
        runtime = RuntimeConfig(
            debug_mode=False,
            max_query_generation_attempts=1,
            max_llm_api_error_retries=1,
            llm_request_timeout_seconds=1,
            memgraph=memgraph,
        )
        prompts = PromptPaths(
            query_generator_system="",
            query_evaluator_system="",
            query_evaluator_user="",
            query_interpreter_system="",
            query_extractor_system="",
            query_extractor_user="",
            fix_instructor_system="",
            fix_instructor_user="",
            instructions_aggregator_system="",
            instructions_aggregator_user="",
        )
        dataset = DatasetConfig(
            name="company",
            input_path=str(dataset_path),
            graph_data_path="",
            nodes_schema_path="",
            relationships_schema_path="",
        )
        return ExperimentConfig(
            name="test",
            output_root="",
            workflows=("single_llm",),
            llms=("openrouter:test/model-a",),
            dataset_axis=("company",),
            graph_axis=None,
            datasets={"company": dataset},
            runtime=runtime,
            prompts=prompts,
        )


if __name__ == "__main__":
    unittest.main()
