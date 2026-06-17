"""Plot metric scores by CypherBench MATCH patterns and RETURN templates.

This module creates Matplotlib radar/spider charts using polar coordinates.
It reads metric result files from the output root configured in YAML, restores
per-example ``from_template`` metadata, and writes one PNG plus one JSON data
file per metric/chart type.

Examples:
  uv run python app/metrics/metrics_by_template_and_patterns/run.py \
    --config configs/experiments/cypherbench_sweep.yaml

  uv run python app/metrics/metrics_by_template_and_patterns/run.py \
    --config configs/experiments/cypherbench_sweep.yaml \
    --metric execution_accuracy
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from dataclasses import field
import glob
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = REPO_ROOT / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from experiment_config import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    ExperimentConfig,
    load_experiment_config,
)

DEFAULT_ORIGINAL_TEST_PATH = (
    REPO_ROOT / "data/benchmarks/CypherBench/cypherbench_original/test.json"
)

KNOWN_METRIC_SUFFIXES = (
    "_answer_denotation",
    "_answer_set_f1",
    "_executable",
    "_execution_accuracy",
    "_provenance_subgraph_jaccard_similarity",
    "_llm_answer_judge",
)
AXIS_LABEL_MAP_FILENAME = "axis_label_map.json"
METHOD_LABEL_MAP_FILENAME = "method_label_map.json"
DEFAULT_AXIS_LABEL_MAP_PATH = Path(__file__).with_name("default_axis_label_map.json")

COLORS = (
    "#4C78A8",
    "#D65F5F",
    "#B07AA1",
    "#F28E2B",
    "#59A14F",
    "#8CD17D",
    "#9C755F",
    "#79706E",
)

METHOD_COLOR_OVERRIDES = {
    "veri_cypher": "#D65F5F",
    "veri_cypher_no_entity_check": "#B07AA1",
}

COMBINED_LLM_PATTERN_CHARTS = (
    ("answer_set_f1_norm", "basic_match_patterns"),
    ("provenance_subgraph_jaccard_similarity", "basic_match_patterns"),
    ("executable", "basic_match_patterns"),
    ("answer_set_f1_norm", "special_match_patterns"),
    ("provenance_subgraph_jaccard_similarity", "special_match_patterns"),
    ("executable", "special_match_patterns"),
)


@dataclass(frozen=True)
class MetricSpec:
    source_metric: str
    metric_id: str
    row_field: str
    title: str


@dataclass(frozen=True)
class ChartSpec:
    chart_id: str
    title_suffix: str
    axis_source: str
    output_suffix: str


@dataclass(frozen=True)
class TemplateMetadata:
    match_category: str
    return_pattern_id: str


@dataclass(frozen=True)
class RowObservation:
    metric_id: str
    metric_title: str
    method: str
    llm: str
    workflow: str
    chart_id: str
    axis: str
    value: float
    metric_path: str
    example_index: int


@dataclass
class AxisAccumulator:
    total: float = 0.0
    count: int = 0

    def add(self, value: float) -> None:
        self.total += value
        self.count += 1

    @property
    def mean(self) -> float:
        if self.count == 0:
            return 0.0
        return self.total / self.count


@dataclass(frozen=True)
class RadarChartData:
    metric_id: str
    metric_title: str
    chart_id: str
    title_suffix: str
    chart_title: str
    axes: tuple[str, ...]
    methods: tuple[str, ...]
    values: dict[str, tuple[float, ...]]
    counts: dict[str, tuple[int, ...]]
    source_files: tuple[str, ...] = field(default_factory=tuple)


METRIC_SPECS = (
    MetricSpec(
        source_metric="executable",
        metric_id="executable",
        row_field="executable",
        title="EX",
    ),
    MetricSpec(
        source_metric="execution_accuracy",
        metric_id="execution_accuracy",
        row_field="execution_accuracy",
        title="EA",
    ),
    MetricSpec(
        source_metric="provenance_subgraph_jaccard_similarity",
        metric_id="provenance_subgraph_jaccard_similarity",
        row_field="provenance_subgraph_jaccard_similarity",
        title="PSJS",
    ),
    MetricSpec(
        source_metric="answer_denotation",
        metric_id="answer_exact_match_norm",
        row_field="answer_exact_match_norm",
        title="Answer Exact Match",
    ),
    MetricSpec(
        source_metric="answer_denotation",
        metric_id="answer_cell_f1_norm",
        row_field="answer_cell_f1_norm",
        title="Answer Cell F1",
    ),
    MetricSpec(
        source_metric="answer_denotation",
        metric_id="answer_row_f1_norm",
        row_field="answer_row_f1_norm",
        title="Answer Row F1",
    ),
    MetricSpec(
        source_metric="answer_set_f1",
        metric_id="answer_set_f1_norm",
        row_field="answer_set_f1_norm",
        title="Answer Set F1",
    ),
    MetricSpec(
        source_metric="llm_answer_judge",
        metric_id="llm_answer_judge",
        row_field="llm_judge_score",
        title="LLM Answer Judge",
    ),
)

CHART_SPECS = (
    ChartSpec(
        chart_id="basic_match_patterns",
        title_suffix="across basic MATCH patterns",
        axis_source="basic_match_category",
        output_suffix="basic_match_patterns",
    ),
    ChartSpec(
        chart_id="special_match_patterns",
        title_suffix="across special MATCH patterns",
        axis_source="special_match_category",
        output_suffix="special_match_patterns",
    ),
    ChartSpec(
        chart_id="return_templates",
        title_suffix="across RETURN templates",
        axis_source="return_pattern_id",
        output_suffix="return_templates",
    ),
)


def main() -> None:
    args = parse_args()
    if args.from_json:
        replot_from_json_inputs(args.from_json, args.out_dir)
        return

    config_path = resolve_config_path(args.config)
    config = load_experiment_config(config_path)
    output_root = resolve_repo_path(config.output_root)
    metric_paths = discover_metric_paths(output_root)
    if not metric_paths:
        raise SystemExit(f"No metric result JSON files found under {output_root}")

    original_examples = load_json_list(resolve_repo_path(args.original_test_path))
    axis_values = build_axis_values(original_examples)
    observations = collect_observations(
        metric_paths=metric_paths,
        config=config,
        original_examples=original_examples,
        selected_metric_ids=set(args.metric or ()),
        series_key=args.series_key,
    )
    if not observations:
        raise SystemExit("No plottable per-example metric observations found.")

    charts = aggregate_chart_data(observations, axis_values)
    output_dir = resolve_output_dir(args.out_dir, output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    axis_label_map = ensure_axis_label_map(output_dir, axis_values)
    method_label_map = ensure_method_label_map(output_dir, charts)

    written: list[Path] = write_chart_outputs(
        charts=charts,
        output_dir=output_dir,
        axis_label_map=axis_label_map,
        method_label_map=method_label_map,
    )

    if args.series_key != "workflow":
        workflow_observations = collect_observations(
            metric_paths=metric_paths,
            config=config,
            original_examples=original_examples,
            selected_metric_ids=set(args.metric or ()),
            series_key="workflow",
        )
    else:
        workflow_observations = observations

    for llm, llm_observations in sorted(
        group_observations_by_llm(workflow_observations).items(),
        key=lambda item: natural_sort_key(item[0]),
    ):
        llm_charts = aggregate_chart_data(llm_observations, axis_values)
        if not llm_charts:
            continue
        llm_output_dir = output_dir / "llm" / safe_path_part(llm)
        llm_method_label_map = ensure_method_label_map(llm_output_dir, llm_charts)
        written.extend(
            write_chart_outputs(
                charts=llm_charts,
                output_dir=llm_output_dir,
                axis_label_map=axis_label_map,
                method_label_map=llm_method_label_map,
            )
        )
        combined_path = llm_output_dir / "pattern_core_metrics.png"
        if write_combined_pattern_png(
            charts=llm_charts,
            chart_keys=COMBINED_LLM_PATTERN_CHARTS,
            output_path=combined_path,
            axis_label_map=axis_label_map,
            method_label_map=llm_method_label_map,
        ):
            written.append(combined_path)

    for path in written:
        print(f"Wrote: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create Matplotlib radar charts for metric scores across CypherBench "
            "MATCH patterns and RETURN templates."
        )
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help=(
            "Experiment YAML path or filename under configs/experiments. "
            f"Default: {DEFAULT_CONFIG_PATH}"
        ),
    )
    parser.add_argument(
        "--from-json",
        nargs="+",
        help=(
            "Replot existing chart-data JSON files, directories, or glob patterns. "
            "When this is set, metric processing from YAML/input results is skipped."
        ),
    )
    parser.add_argument(
        "--original-test-path",
        type=Path,
        default=DEFAULT_ORIGINAL_TEST_PATH,
        help=(
            "CypherBench original test JSON used to define all categorical axes. "
            f"Default: {DEFAULT_ORIGINAL_TEST_PATH}"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help=(
            "Output directory. Default: <experiment.output_root>/metric_plots/"
            "metrics_by_template_and_patterns."
        ),
    )
    parser.add_argument(
        "--metric",
        action="append",
        choices=tuple(spec.metric_id for spec in METRIC_SPECS),
        help="Metric id to plot. Can be passed multiple times. Default: all.",
    )
    parser.add_argument(
        "--series-key",
        choices=("llm", "workflow", "workflow_llm", "experiment"),
        default="llm",
        help=(
            "How to group methods/lines/colors. Use workflow to compare workflow "
            "configurations at fixed LLM. Default: llm."
        ),
    )
    return parser.parse_args()


def resolve_config_path(raw_path: str) -> Path:
    path = Path(raw_path)
    candidates = [
        path,
        REPO_ROOT / path,
        REPO_ROOT / "configs" / "experiments" / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Experiment config not found. Tried:\n"
        + "\n".join(f"- {candidate}" for candidate in candidates)
    )


def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def resolve_output_dir(out_dir: Path | None, output_root: Path) -> Path:
    if out_dir is not None:
        return resolve_repo_path(out_dir)
    return output_root / "metric_plots" / "metrics_by_template_and_patterns"


def ensure_axis_label_map(
    output_dir: Path,
    axis_values: dict[str, tuple[str, ...]],
) -> dict[str, str]:
    axes = [axis for values in axis_values.values() for axis in values]
    return ensure_axis_label_map_for_axes(output_dir, axes)


def ensure_axis_label_map_for_axes(
    output_dir: Path,
    axes: list[str] | tuple[str, ...],
) -> dict[str, str]:
    defaults = load_default_axis_label_map()
    for axis in axes:
        defaults.setdefault(axis, display_axis_label(axis))
    generated_fallbacks = {axis: display_axis_label(axis) for axis in defaults}
    return ensure_label_map(
        output_dir / AXIS_LABEL_MAP_FILENAME,
        defaults,
        replace_if_current=generated_fallbacks,
    )


def ensure_method_label_map(
    output_dir: Path,
    charts: list[RadarChartData],
) -> dict[str, str]:
    defaults = {method: method for chart in charts for method in chart.methods}
    return ensure_label_map(output_dir / METHOD_LABEL_MAP_FILENAME, defaults)


def ensure_label_map(
    path: Path,
    defaults: dict[str, str],
    *,
    replace_if_current: dict[str, str] | None = None,
) -> dict[str, str]:
    current = load_label_map(path)
    updated = dict(current)
    changed = False
    replace_if_current = replace_if_current or {}
    for key, value in sorted(
        defaults.items(), key=lambda item: natural_sort_key(item[0])
    ):
        if key not in updated:
            updated[key] = value
            changed = True
        elif updated[key] == replace_if_current.get(key) and updated[key] != value:
            updated[key] = value
            changed = True
    if changed or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(updated, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return updated


def write_chart_outputs(
    *,
    charts: list[RadarChartData],
    output_dir: Path,
    axis_label_map: dict[str, str],
    method_label_map: dict[str, str],
) -> list[Path]:
    written: list[Path] = []
    for chart in charts:
        metric_dir = output_dir / chart.metric_id
        metric_dir.mkdir(parents=True, exist_ok=True)
        data_path = metric_dir / f"{chart.metric_id}_{chart.chart_id}.json"
        png_path = metric_dir / f"{chart.metric_id}_{chart.chart_id}.png"
        data_path.write_text(
            json.dumps(chart_to_json(chart), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        plot_radar_chart(
            chart_from_json(load_json_object(data_path)),
            png_path,
            axis_label_map=axis_label_map,
            method_label_map=method_label_map,
        )
        written.extend([data_path, png_path])
    return written


def group_observations_by_llm(
    observations: list[RowObservation],
) -> dict[str, list[RowObservation]]:
    grouped: dict[str, list[RowObservation]] = defaultdict(list)
    for observation in observations:
        grouped[observation.llm or "unknown-model"].append(observation)
    return grouped


def safe_path_part(value: str) -> str:
    path_part = re.sub(r"[^a-z0-9_.-]+", "-", value.strip().lower())
    return path_part.strip("-") or "unknown"


def load_label_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    payload = load_json_object(path)
    return {
        str(key): str(value)
        for key, value in payload.items()
        if isinstance(key, str) and isinstance(value, str)
    }


def load_default_axis_label_map() -> dict[str, str]:
    return load_label_map(DEFAULT_AXIS_LABEL_MAP_PATH)


def replot_from_json_inputs(inputs: list[str], out_dir: Path | None) -> None:
    json_paths = discover_chart_json_paths(inputs)
    if not json_paths:
        raise SystemExit("No chart-data JSON files found.")

    written = []
    for json_path in json_paths:
        chart = chart_from_json(load_json_object(json_path))
        output_path = replot_output_path(json_path, chart, out_dir)
        mapping_dir = mapping_dir_for_json(json_path, out_dir)
        plot_radar_chart(
            chart,
            output_path,
            axis_label_map=ensure_axis_label_map_for_axes(mapping_dir, chart.axes),
            method_label_map=load_label_map(mapping_dir / METHOD_LABEL_MAP_FILENAME),
        )
        written.append(output_path)

    for path in written:
        print(f"Wrote: {path}")


def discover_chart_json_paths(inputs: list[str]) -> list[Path]:
    paths: set[Path] = set()
    for raw_input in inputs:
        candidates = (
            [Path(path) for path in glob.glob(raw_input, recursive=True)]
            if has_glob(raw_input)
            else [Path(raw_input)]
        )
        for candidate in candidates:
            candidate = resolve_repo_path(candidate)
            if candidate.is_dir():
                paths.update(
                    path
                    for path in candidate.rglob("*.json")
                    if is_chart_data_json(path)
                )
            elif candidate.is_file() and is_chart_data_json(candidate):
                paths.add(candidate)
    return sorted(paths)


def has_glob(value: str) -> bool:
    return any(char in value for char in "*?[")


def is_chart_data_json(path: Path) -> bool:
    try:
        payload = load_json_object(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return all(key in payload for key in ("metric_id", "chart_id", "axes", "values"))


def replot_output_path(
    json_path: Path,
    chart: RadarChartData,
    out_dir: Path | None,
) -> Path:
    if out_dir is None:
        return json_path.with_suffix(".png")
    output_dir = resolve_repo_path(out_dir) / chart.metric_id
    return output_dir / f"{json_path.stem}.png"


def mapping_dir_for_json(json_path: Path, out_dir: Path | None) -> Path:
    if out_dir is not None:
        return resolve_repo_path(out_dir)
    for candidate in (json_path.parent, *json_path.parents):
        if (candidate / AXIS_LABEL_MAP_FILENAME).exists() or (
            candidate / METHOD_LABEL_MAP_FILENAME
        ).exists():
            return candidate
    return json_path.parent


def discover_metric_paths(output_root: Path) -> list[Path]:
    paths: set[Path] = set()
    for suffix in KNOWN_METRIC_SUFFIXES:
        paths.update(output_root.rglob(f"*{suffix}.json"))
    return sorted(path for path in paths if path.is_file())


def load_json_list(path: Path) -> list[Any]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list: {path}")
    return payload


def load_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def build_axis_values(original_examples: list[Any]) -> dict[str, tuple[str, ...]]:
    basic = set()
    special = set()
    returns = set()
    for example in original_examples:
        template = template_from_raw(example)
        if template is None:
            continue
        if template.match_category.startswith("basic_"):
            basic.add(template.match_category)
        elif template.match_category.startswith("special_"):
            special.add(template.match_category)
        returns.add(template.return_pattern_id)

    return {
        "basic_match_patterns": tuple(sorted(basic, key=natural_sort_key)),
        "special_match_patterns": tuple(sorted(special, key=natural_sort_key)),
        "return_templates": tuple(sorted(returns, key=natural_sort_key)),
    }


def collect_observations(
    *,
    metric_paths: list[Path],
    config: ExperimentConfig,
    original_examples: list[Any],
    selected_metric_ids: set[str],
    series_key: str,
) -> list[RowObservation]:
    original_index = OriginalExampleIndex(original_examples)
    dataset_cache: dict[str, list[Any]] = {}
    source_cache: dict[Path, list[Any]] = {}
    observations: list[RowObservation] = []

    for metric_path in metric_paths:
        payload = load_json_object(metric_path)
        rows = payload.get("results")
        if not isinstance(rows, list):
            continue

        source_metric = str(payload.get("metric") or "")
        specs = [
            spec
            for spec in METRIC_SPECS
            if spec.source_metric == source_metric
            and (not selected_metric_ids or spec.metric_id in selected_metric_ids)
        ]
        if not specs:
            continue

        dataset_examples = dataset_examples_for_payload(
            payload=payload,
            config=config,
            cache=dataset_cache,
        )
        source_examples = source_examples_for_payload(
            payload=payload,
            cache=source_cache,
        )
        workflow = str(payload.get("workflow") or "unknown-workflow")
        llm = short_model_name(str(payload.get("llm_model") or "unknown-model"))
        method = method_name(payload, metric_path, series_key)

        for row_position, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            example_index = int(row.get("example_index") or row_position + 1)
            template = resolve_template_metadata(
                row=row,
                row_position=row_position,
                example_index=example_index,
                dataset_examples=dataset_examples,
                source_examples=source_examples,
                original_index=original_index,
            )
            if template is None:
                continue

            for spec in specs:
                value = as_float(row.get(spec.row_field))
                if value is None:
                    continue
                observations.extend(
                    observations_for_template(
                        metric_path=metric_path,
                        spec=spec,
                        method=method,
                        llm=llm,
                        workflow=workflow,
                        template=template,
                        value=max(0.0, min(1.0, value)),
                        example_index=example_index,
                    )
                )

    return observations


def dataset_examples_for_payload(
    *,
    payload: dict[str, Any],
    config: ExperimentConfig,
    cache: dict[str, list[Any]],
) -> list[Any]:
    dataset_name = str(payload.get("dataset") or payload.get("graph") or "")
    dataset = config.datasets.get(dataset_name)
    if dataset is None:
        return []
    input_path = dataset.input_path
    if input_path not in cache:
        cache[input_path] = load_json_list(resolve_repo_path(input_path))
    return cache[input_path]


def source_examples_for_payload(
    *,
    payload: dict[str, Any],
    cache: dict[Path, list[Any]],
) -> list[Any]:
    source_result_path = payload.get("source_result_path")
    if not isinstance(source_result_path, str) or not source_result_path:
        return []
    path = resolve_repo_path(source_result_path)
    if not path.exists():
        return []
    if path not in cache:
        cache[path] = load_json_list(path)
    return cache[path]


def resolve_template_metadata(
    *,
    row: dict[str, Any],
    row_position: int,
    example_index: int,
    dataset_examples: list[Any],
    source_examples: list[Any],
    original_index: "OriginalExampleIndex",
) -> TemplateMetadata | None:
    for candidate in (
        row,
        item_by_position(source_examples, row_position),
        item_by_position(dataset_examples, example_index - 1),
    ):
        template = template_from_raw(candidate)
        if template is not None:
            return template

    indexed = original_index.find(row)
    return template_from_raw(indexed)


def item_by_position(values: list[Any], index: int) -> Any:
    if 0 <= index < len(values):
        return values[index]
    return None


def template_from_raw(value: Any) -> TemplateMetadata | None:
    if not isinstance(value, dict):
        return None
    raw_template = value.get("from_template")
    if not isinstance(raw_template, dict):
        return None
    match_category = raw_template.get("match_category")
    return_pattern_id = raw_template.get("return_pattern_id")
    if not isinstance(match_category, str) or not isinstance(return_pattern_id, str):
        return None
    return TemplateMetadata(
        match_category=match_category,
        return_pattern_id=return_pattern_id,
    )


def observations_for_template(
    *,
    metric_path: Path,
    spec: MetricSpec,
    method: str,
    llm: str,
    workflow: str,
    template: TemplateMetadata,
    value: float,
    example_index: int,
) -> list[RowObservation]:
    observations = [
        RowObservation(
            metric_id=spec.metric_id,
            metric_title=spec.title,
            method=method,
            llm=llm,
            workflow=workflow,
            chart_id="return_templates",
            axis=template.return_pattern_id,
            value=value,
            metric_path=relative_path(metric_path),
            example_index=example_index,
        )
    ]
    if template.match_category.startswith("basic_"):
        observations.append(
            RowObservation(
                metric_id=spec.metric_id,
                metric_title=spec.title,
                method=method,
                llm=llm,
                workflow=workflow,
                chart_id="basic_match_patterns",
                axis=template.match_category,
                value=value,
                metric_path=relative_path(metric_path),
                example_index=example_index,
            )
        )
    elif template.match_category.startswith("special_"):
        observations.append(
            RowObservation(
                metric_id=spec.metric_id,
                metric_title=spec.title,
                method=method,
                llm=llm,
                workflow=workflow,
                chart_id="special_match_patterns",
                axis=template.match_category,
                value=value,
                metric_path=relative_path(metric_path),
                example_index=example_index,
            )
        )
    return observations


def aggregate_chart_data(
    observations: list[RowObservation],
    axis_values: dict[str, tuple[str, ...]],
) -> list[RadarChartData]:
    grouped: dict[tuple[str, str, str, str], AxisAccumulator] = defaultdict(
        AxisAccumulator
    )
    source_files: dict[tuple[str, str], set[str]] = defaultdict(set)
    titles: dict[str, str] = {}
    methods_by_chart: dict[tuple[str, str], set[str]] = defaultdict(set)

    for observation in observations:
        grouped[
            (
                observation.metric_id,
                observation.chart_id,
                observation.method,
                observation.axis,
            )
        ].add(observation.value)
        source_files[(observation.metric_id, observation.chart_id)].add(
            observation.metric_path
        )
        titles[observation.metric_id] = observation.metric_title
        methods_by_chart[(observation.metric_id, observation.chart_id)].add(
            observation.method
        )

    charts = []
    for spec in METRIC_SPECS:
        for chart_spec in CHART_SPECS:
            key = (spec.metric_id, chart_spec.chart_id)
            axes = axis_values[chart_spec.chart_id]
            methods = tuple(sorted(methods_by_chart.get(key, ()), key=natural_sort_key))
            if not methods:
                continue
            values_by_method: dict[str, tuple[float, ...]] = {}
            counts_by_method: dict[str, tuple[int, ...]] = {}
            for method in methods:
                values = []
                counts = []
                for axis in axes:
                    accumulator = grouped.get(
                        (spec.metric_id, chart_spec.chart_id, method, axis)
                    )
                    values.append(accumulator.mean if accumulator is not None else 0.0)
                    counts.append(accumulator.count if accumulator is not None else 0)
                values_by_method[method] = tuple(values)
                counts_by_method[method] = tuple(counts)

            charts.append(
                RadarChartData(
                    metric_id=spec.metric_id,
                    metric_title=titles.get(spec.metric_id, spec.title),
                    chart_id=chart_spec.chart_id,
                    title_suffix=chart_spec.title_suffix,
                    chart_title=f"{spec.title} {chart_spec.title_suffix}",
                    axes=axes,
                    methods=methods,
                    values=values_by_method,
                    counts=counts_by_method,
                    source_files=tuple(sorted(source_files.get(key, ()))),
                )
            )
    return charts


def plot_radar_chart(
    chart: RadarChartData,
    output_path: Path,
    *,
    axis_label_map: dict[str, str] | None = None,
    method_label_map: dict[str, str] | None = None,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    if not chart.axes:
        return

    axis_count = len(chart.axes)
    angles = np.linspace(0, 2 * np.pi, axis_count, endpoint=False).tolist()
    closed_angles = [*angles, angles[0]]

    fig = plt.figure(figsize=(9.6, 6.4), facecolor="white")
    ax = fig.add_subplot(111, polar=True, facecolor="white")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.xaxis.set_zorder(20)
    ax.yaxis.set_zorder(20)

    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=11)
    apply_label_background(ax.get_yticklabels(), alpha=0.6, pad=1.4)
    ax.set_rlabel_position(0)

    axis_label_map = axis_label_map or {}
    method_label_map = method_label_map or {}
    axis_labels = [
        axis_label_map.get(axis, display_axis_label(axis)) for axis in chart.axes
    ]
    axis_font_size = axis_label_font_size(axis_labels)

    ax.set_xticks(angles)
    ax.set_xticklabels(axis_labels, fontsize=axis_font_size)
    for label in ax.get_xticklabels():
        label.set_linespacing(1.15)
    apply_label_background(ax.get_xticklabels(), alpha=0.6, pad=2.0)
    ax.tick_params(axis="x", pad=16 if axis_font_size <= 10 else 12)
    ax.spines["polar"].set_visible(False)
    ax.grid(False)

    draw_polygon_grid(ax, angles)
    for angle in angles:
        ax.plot([angle, angle], [0, 1], color="#777777", linewidth=0.8, zorder=1)

    for index, method in enumerate(chart.methods):
        values = list(chart.values[method])
        closed_values = [*values, values[0]]
        color = method_color(method, index)
        ax.plot(
            closed_angles,
            closed_values,
            color=color,
            linewidth=1.8,
            marker="o",
            markersize=3,
            label=display_method_label(method_label_map.get(method, method)),
            zorder=3,
        )
        ax.fill(closed_angles, closed_values, color=color, alpha=0.12, zorder=2)

    title = radar_chart_title(chart)
    if title:
        ax.set_title(title, fontsize=15, fontweight="bold", linespacing=1.05, pad=48)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=min(4, max(1, len(chart.methods))),
        frameon=False,
        fontsize=12,
        prop={"weight": "normal", "size": 12},
    )
    fig.tight_layout(pad=1.2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path,
        format="png",
        facecolor="white",
        bbox_inches="tight",
        dpi=300,
    )
    plt.close(fig)


def write_combined_pattern_png(
    *,
    charts: list[RadarChartData],
    chart_keys: tuple[tuple[str, str], ...],
    output_path: Path,
    axis_label_map: dict[str, str],
    method_label_map: dict[str, str],
) -> bool:
    chart_by_key = {(chart.metric_id, chart.chart_id): chart for chart in charts}
    selected_charts = [
        chart_by_key[key]
        for key in chart_keys
        if key in chart_by_key and chart_by_key[key].axes
    ]
    if len(selected_charts) != len(chart_keys):
        return False

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13.0, 10.1),
        subplot_kw={"polar": True},
        facecolor="white",
    )
    handles: list[Any] = []
    labels: list[str] = []
    for ax, chart in zip(axes.flat, selected_charts, strict=True):
        current_handles, current_labels = plot_radar_axes(
            ax,
            chart=chart,
            axis_label_map=axis_label_map,
            method_label_map=method_label_map,
            compact=True,
        )
        if not handles:
            handles = current_handles
            labels = current_labels

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=min(4, max(1, len(labels))),
        frameon=True,
        fancybox=False,
        edgecolor="#777777",
        facecolor="white",
        fontsize=12,
        prop={"weight": "normal", "size": 12},
    )
    fig.subplots_adjust(
        left=0.02,
        right=0.98,
        bottom=0.13,
        top=0.82,
        wspace=-0.10,
        hspace=0.98,
    )
    add_combined_pattern_row_titles(fig, axes)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path,
        format="png",
        facecolor="white",
        bbox_inches="tight",
        dpi=300,
    )
    plt.close(fig)
    return True


def add_combined_pattern_row_titles(fig: Any, axes: Any) -> None:
    row_titles = ("Basic MATCH patterns", "Special MATCH patterns")
    row_title_offsets = (0.115, 0.115)
    for row_index, row_title in enumerate(row_titles):
        row_axes = axes[row_index, :]
        positions = [ax.get_position() for ax in row_axes]
        left = min(position.x0 for position in positions)
        right = max(position.x1 for position in positions)
        top = max(position.y1 for position in positions)
        fig.text(
            (left + right) / 2,
            top + row_title_offsets[row_index],
            row_title,
            ha="center",
            va="bottom",
            fontsize=15,
            fontweight="bold",
        )


def plot_radar_axes(
    ax: Any,
    *,
    chart: RadarChartData,
    axis_label_map: dict[str, str],
    method_label_map: dict[str, str],
    compact: bool,
) -> tuple[list[Any], list[str]]:
    import numpy as np

    axis_count = len(chart.axes)
    angles = np.linspace(0, 2 * np.pi, axis_count, endpoint=False).tolist()
    closed_angles = [*angles, angles[0]]

    ax.set_facecolor("white")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.xaxis.set_zorder(20)
    ax.yaxis.set_zorder(20)

    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=10)
    apply_label_background(ax.get_yticklabels(), alpha=0.6, pad=1.4)
    ax.set_rlabel_position(0)

    axis_labels = [
        compact_axis_label(axis, axis_label_map.get(axis, display_axis_label(axis)))
        if compact
        else axis_label_map.get(axis, display_axis_label(axis))
        for axis in chart.axes
    ]
    axis_label_overrides = compact_axis_label_overrides(chart.axes, axis_labels)
    axis_font_size = 11 if compact else axis_label_font_size(axis_labels)
    ax.set_xticks(angles)
    ax.set_xticklabels(axis_labels, fontsize=axis_font_size)
    x_tick_labels = ax.get_xticklabels()
    for label in x_tick_labels:
        label.set_linespacing(1.15)
    if compact:
        x_tick_labels.extend(
            add_compact_axis_label_overrides(ax, x_tick_labels, axis_label_overrides)
        )
    apply_label_background(x_tick_labels, alpha=0.6, pad=2.0)
    ax.tick_params(axis="x", pad=14 if compact else 12)
    ax.spines["polar"].set_visible(False)
    ax.grid(False)

    draw_polygon_grid(ax, angles)
    for angle in angles:
        ax.plot([angle, angle], [0, 1], color="#777777", linewidth=0.8, zorder=1)

    handles: list[Any] = []
    labels: list[str] = []
    for index, method in enumerate(chart.methods):
        values = list(chart.values[method])
        closed_values = [*values, values[0]]
        color = method_color(method, index)
        label = display_method_label(method_label_map.get(method, method))
        (line,) = ax.plot(
            closed_angles,
            closed_values,
            color=color,
            linewidth=1.8,
            marker="o",
            markersize=3,
            label=label,
            zorder=3,
        )
        ax.fill(closed_angles, closed_values, color=color, alpha=0.12, zorder=2)
        handles.append(line)
        labels.append(label)

    title = radar_chart_title(chart)
    if title:
        ax.set_title(
            compact_radar_chart_title(chart) if compact else title,
            fontsize=14 if compact else 15,
            fontweight="bold",
            linespacing=1.05,
            pad=24 if compact else 48,
        )
    return handles, labels


def compact_axis_label(axis: str, label: str) -> str:
    if axis == "basic_(n)=(m0)":
        return "$\\mathtt{(n)=(m0)}$"
    return label


def compact_axis_label_overrides(
    axes: tuple[str, ...], labels: list[str]
) -> dict[int, str]:
    overrides: dict[int, str] = {}
    for index, axis in enumerate(axes):
        if axis == "basic_(n)=(m0)":
            overrides[index] = labels[index]
            labels[index] = ""
    return overrides


def add_compact_axis_label_overrides(
    ax: Any, labels: list[Any], label_overrides: dict[int, str]
) -> list[Any]:
    override_labels: list[Any] = []
    for index, label_text in label_overrides.items():
        label = labels[index]
        theta, radius = label.get_position()
        override_labels.append(
            ax.text(
                theta + 0.28,
                radius + 1.13,
                label_text,
                fontsize=label.get_fontsize(),
                ha="center",
                va="center",
                linespacing=1.15,
                clip_on=False,
            )
        )
    return override_labels


def draw_polygon_grid(ax: Any, angles: list[float]) -> None:
    for radius in [0.2, 0.4, 0.6, 0.8, 1.0]:
        grid_angles = [*angles, angles[0]]
        grid_values = [radius] * len(grid_angles)
        ax.plot(
            grid_angles,
            grid_values,
            color="#777777",
            linewidth=0.8,
            linestyle="--",
            alpha=0.42,
            zorder=1,
        )


def apply_label_background(labels: list[Any], *, alpha: float, pad: float) -> None:
    for label in labels:
        label.set_zorder(10)
        label.set_bbox(
            {
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": alpha,
                "boxstyle": f"round,pad={pad / 10}",
            }
        )
        if label.get_bbox_patch() is not None:
            label.get_bbox_patch().set_zorder(9.5)


def display_method_label(label: str) -> str:
    return {
        "single_llm": "Single LLM",
        "veri_cypher": "VeriCypher",
        "veri_cypher_no_entity_check": "VeriCypher\n(no entity check)",
    }.get(label, label)


def method_color(method: str, index: int) -> str:
    return METHOD_COLOR_OVERRIDES.get(method, COLORS[index % len(COLORS)])


def radar_chart_title(chart: RadarChartData) -> str | None:
    metric_labels = {
        "provenance_subgraph_jaccard_similarity": "Mean PSJS",
        "executable": "Executables",
        "answer_set_f1_norm": "Mean Norm. Answer Set F1",
    }
    chart_labels = {
        "basic_match_patterns": "across basic MATCH patterns",
        "special_match_patterns": "across special MATCH patterns",
        "return_templates": "across RETURN templates",
    }
    metric_label = metric_labels.get(chart.metric_id)
    chart_label = chart_labels.get(chart.chart_id)
    if metric_label is None or chart_label is None:
        return None
    return f"{metric_label}\n{chart_label}"


def compact_radar_chart_title(chart: RadarChartData) -> str:
    metric_labels = {
        "provenance_subgraph_jaccard_similarity": "Mean PSJS",
        "answer_set_f1_norm": "Mean Norm. Answer Set F1",
        "executable": "Executables",
    }
    return metric_labels.get(chart.metric_id, chart.metric_title)


def chart_to_json(chart: RadarChartData) -> dict[str, Any]:
    return {
        "metric_id": chart.metric_id,
        "metric_title": chart.metric_title,
        "chart_id": chart.chart_id,
        "title_suffix": chart.title_suffix,
        "chart_title": chart.chart_title,
        "radial_scale": {"min": 0.0, "max": 1.0, "ticks": [0.2, 0.4, 0.6, 0.8, 1.0]},
        "axes": list(chart.axes),
        "methods": list(chart.methods),
        "values": {method: list(values) for method, values in chart.values.items()},
        "counts": {method: list(counts) for method, counts in chart.counts.items()},
        "source_files": list(chart.source_files),
    }


def chart_from_json(payload: dict[str, Any]) -> RadarChartData:
    metric_id = required_string(payload, "metric_id")
    metric_title = required_string(payload, "metric_title")
    chart_id = required_string(payload, "chart_id")
    title_suffix = string_value(payload.get("title_suffix"))
    chart_title = (
        f"{metric_title} {title_suffix}".strip()
        if title_suffix
        else required_string(payload, "chart_title")
    )
    axes = required_string_tuple(payload, "axes")
    methods = required_string_tuple(payload, "methods")
    raw_values = payload.get("values")
    raw_counts = payload.get("counts", {})
    if not isinstance(raw_values, dict):
        raise ValueError("Chart JSON must contain object field: values")
    if not isinstance(raw_counts, dict):
        raise ValueError("Chart JSON field counts must be an object when present")

    values: dict[str, tuple[float, ...]] = {}
    counts: dict[str, tuple[int, ...]] = {}
    for method in methods:
        values[method] = numeric_tuple(
            raw_values.get(method), len(axes), "values", method
        )
        counts[method] = integer_tuple(
            raw_counts.get(method), len(axes), "counts", method
        )

    source_files_raw = payload.get("source_files", [])
    source_files = (
        tuple(str(value) for value in source_files_raw)
        if isinstance(source_files_raw, list)
        else ()
    )
    return RadarChartData(
        metric_id=metric_id,
        metric_title=metric_title,
        chart_id=chart_id,
        title_suffix=title_suffix,
        chart_title=chart_title,
        axes=axes,
        methods=methods,
        values=values,
        counts=counts,
        source_files=source_files,
    )


def required_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Chart JSON must contain non-empty string field: {key}")
    return value


def string_value(value: Any) -> str:
    return value if isinstance(value, str) else ""


def required_string_tuple(payload: dict[str, Any], key: str) -> tuple[str, ...]:
    value = payload.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"Chart JSON must contain string list field: {key}")
    return tuple(value)


def numeric_tuple(
    value: Any,
    expected_length: int,
    field_name: str,
    method: str,
) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != expected_length:
        raise ValueError(
            f"Chart JSON {field_name}.{method} must be a list of {expected_length} values"
        )
    result = []
    for item in value:
        parsed = as_float(item)
        if parsed is None:
            raise ValueError(
                f"Chart JSON {field_name}.{method} contains non-numeric value"
            )
        result.append(max(0.0, min(1.0, parsed)))
    return tuple(result)


def integer_tuple(
    value: Any,
    expected_length: int,
    field_name: str,
    method: str,
) -> tuple[int, ...]:
    if value is None:
        return tuple(0 for _ in range(expected_length))
    if not isinstance(value, list) or len(value) != expected_length:
        raise ValueError(
            f"Chart JSON {field_name}.{method} must be a list of {expected_length} values"
        )
    return tuple(int(item) for item in value)


def method_name(payload: dict[str, Any], path: Path, series_key: str) -> str:
    workflow = str(payload.get("workflow") or "unknown-workflow")
    model = short_model_name(str(payload.get("llm_model") or "unknown-model"))
    if series_key == "workflow":
        return workflow
    if series_key == "workflow_llm":
        return f"{workflow} / {model}"
    if series_key == "experiment":
        experiment_id = str(payload.get("experiment_result_id") or path.stem)
        timestamp = timestamp_suffix(experiment_id)
        return f"{model} {timestamp}".strip()
    return model


def short_model_name(model_id: str) -> str:
    model = model_id.split(":", maxsplit=1)[-1]
    model = model.split("/")[-1]
    return model or model_id


def timestamp_suffix(value: str) -> str:
    match = re.search(r"_(\d{8}_\d{6})$", value)
    return match.group(1) if match else ""


def display_axis_label(axis: str) -> str:
    label = axis
    for prefix in ("basic_", "special_"):
        label = label.removeprefix(prefix)
    label = label.replace("optional-match", "Optional\nMatch")
    label = label.replace("three-node-groupby", "Group By")
    label = label.replace("time-sensitive", "Time-sensitive")
    label = label.replace("_", "\n")
    return label


def axis_label_font_size(labels: list[str]) -> int:
    if not labels:
        return 12
    max_line_length = max(
        len(line) for label in labels for line in label.splitlines() or [label]
    )
    if max_line_length >= 39:
        return 10
    if max_line_length >= 30:
        return 10
    if max_line_length >= 22:
        return 11
    return 12


def as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        return float(value)
    return None


def natural_sort_key(value: str) -> list[object]:
    parts = re.split(r"(\d+)", value.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


class OriginalExampleIndex:
    def __init__(self, examples: list[Any]) -> None:
        self.by_qid: dict[str, dict[str, Any]] = {}
        self.by_question: dict[str, dict[str, Any]] = {}
        self.by_code: dict[str, dict[str, Any]] = {}
        for example in examples:
            if not isinstance(example, dict):
                continue
            qid = example.get("qid")
            if isinstance(qid, str):
                self.by_qid[qid] = example
            question = example.get("question") or example.get("nl_question")
            if isinstance(question, str):
                self.by_question[normalize_text(question)] = example
            code = (
                example.get("expected_code")
                or example.get("code")
                or example.get("gold_cypher")
            )
            if isinstance(code, str):
                self.by_code[normalize_text(code)] = example

    def find(self, row: dict[str, Any]) -> dict[str, Any] | None:
        qid = row.get("qid")
        if isinstance(qid, str) and qid in self.by_qid:
            return self.by_qid[qid]
        question = row.get("question") or row.get("nl_question")
        if isinstance(question, str):
            match = self.by_question.get(normalize_text(question))
            if match is not None:
                return match
        code = row.get("expected_code") or row.get("code") or row.get("gold_cypher")
        if isinstance(code, str):
            match = self.by_code.get(normalize_text(code))
            if match is not None:
                return match
        return None


def normalize_text(value: str) -> str:
    return " ".join(value.split())


if __name__ == "__main__":
    main()
