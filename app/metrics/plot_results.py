"""Draw radar charts from saved metric result JSON files.

The script writes one PNG per metric score and aggregates repeated runs by graph/dataset.

Examples:
  uv run python app/metrics/plot_results.py experimental_results/CypherBench_parallel

  uv run python app/metrics/plot_results.py \
    'experimental_results/CypherBench_parallel/**/*.json' \
    --out-dir experimental_results/CypherBench_parallel/metric_plots

  uv run python app/metrics/plot_results.py experimental_results/CypherBench_parallel \
    --series-key llm
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import glob
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = REPO_ROOT / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

KNOWN_METRIC_SUFFIXES = (
    "_answer_denotation",
    "_answer_set_f1",
    "_executable",
    "_execution_accuracy",
    "_provenance_subgraph_jaccard_similarity",
    "_llm_answer_judge",
)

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

SERIES_COLOR_OVERRIDES = {
    "veri_cypher": "#D65F5F",
    "veri_cypher_no_entity_check": "#B07AA1",
}

COMBINED_DOMAIN_METRIC_IDS = (
    "executable",
    "answer_set_f1_norm",
    "provenance_subgraph_jaccard_similarity",
)


@dataclass(frozen=True)
class MetricSpec:
    source_metric: str
    metric_id: str
    mean_field: str
    row_field: str
    title: str


@dataclass(frozen=True)
class MetricObservation:
    metric_id: str
    title: str
    graph: str
    series: str
    value: float
    weight: float
    path: Path
    workflow: str = ""
    llm: str = ""


@dataclass(frozen=True)
class ChartData:
    metric_id: str
    title: str
    graphs: tuple[str, ...]
    series: tuple[str, ...]
    values: dict[tuple[str, str], float]
    counts: dict[tuple[str, str], int]


METRIC_SPECS = (
    MetricSpec(
        source_metric="executable",
        metric_id="executable",
        mean_field="mean_executable",
        row_field="executable",
        title="Executable",
    ),
    MetricSpec(
        source_metric="execution_accuracy",
        metric_id="execution_accuracy",
        mean_field="mean_execution_accuracy",
        row_field="execution_accuracy",
        title="Execution Accuracy",
    ),
    MetricSpec(
        source_metric="provenance_subgraph_jaccard_similarity",
        metric_id="provenance_subgraph_jaccard_similarity",
        mean_field="mean_provenance_subgraph_jaccard_similarity",
        row_field="provenance_subgraph_jaccard_similarity",
        title="Provenance Subgraph Jaccard Similarity",
    ),
    MetricSpec(
        source_metric="answer_denotation",
        metric_id="answer_exact_match_norm",
        mean_field="mean_answer_exact_match_norm",
        row_field="answer_exact_match_norm",
        title="Answer Exact Match",
    ),
    MetricSpec(
        source_metric="answer_denotation",
        metric_id="answer_cell_f1_norm",
        mean_field="mean_answer_cell_f1_norm",
        row_field="answer_cell_f1_norm",
        title="Answer Cell F1",
    ),
    MetricSpec(
        source_metric="answer_denotation",
        metric_id="answer_row_f1_norm",
        mean_field="mean_answer_row_f1_norm",
        row_field="answer_row_f1_norm",
        title="Answer Row F1",
    ),
    MetricSpec(
        source_metric="answer_set_f1",
        metric_id="answer_set_f1_norm",
        mean_field="mean_answer_set_f1_norm",
        row_field="answer_set_f1_norm",
        title="Answer Set F1",
    ),
    MetricSpec(
        source_metric="llm_answer_judge",
        metric_id="llm_answer_judge",
        mean_field="mean_llm_judge_score",
        row_field="llm_judge_score",
        title="LLM Answer Judge",
    ),
)


def main() -> None:
    args = parse_args()
    metric_paths = discover_metric_paths(args.inputs)
    if not metric_paths:
        raise SystemExit("No metric result JSON files found.")

    out_dir = resolve_out_dir(args.out_dir, metric_paths)

    if args.series_key is None:
        written = write_comparison_plot_tree(
            metric_paths=metric_paths,
            out_dir=out_dir,
            selected_metric_ids=set(args.metric or ()),
            title_prefix=args.title_prefix,
            max_value=args.max_value,
            show_title=not args.hide_title,
        )
    else:
        observations = load_observations(
            metric_paths,
            series_key=args.series_key,
            selected_metric_ids=set(args.metric or ()),
        )
        if not observations:
            raise SystemExit("No plottable metric scores found in the selected files.")
        written = write_chart_set(
            charts=aggregate_observations(observations),
            out_dir=out_dir,
            title_prefix=args.title_prefix,
            max_value=args.max_value,
            show_title=not args.hide_title,
        )

    if not written:
        raise SystemExit("No plottable metric scores found in the selected files.")

    for path in written:
        print(f"Wrote plot: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Draw one radar PNG per metric score from saved experiment metric JSONs, "
            "aggregated by graph/dataset."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Metric result JSON files, directories, or glob patterns.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Output directory. Default: <first input directory>/metric_plots.",
    )
    parser.add_argument(
        "--series-key",
        choices=("llm", "workflow", "workflow_llm", "experiment"),
        default=None,
        help=(
            "How to group colored lines for one flat plot set. By default, writes "
            "both metric_plots/llm/<model>/ and metric_plots/workflow/<workflow>/."
        ),
    )
    parser.add_argument(
        "--metric",
        action="append",
        choices=tuple(spec.metric_id for spec in METRIC_SPECS),
        help="Metric id to plot. Can be passed multiple times. Default: all.",
    )
    parser.add_argument(
        "--title-prefix",
        default="",
        help="Optional prefix prepended to every chart title.",
    )
    parser.add_argument(
        "--max-value",
        type=float,
        default=1.0,
        help="Outer radar grid value. Metric scores are expected on a 0..1 scale.",
    )
    parser.add_argument(
        "--hide-title",
        action="store_true",
        help="Hide the metric title inside the PNG for a tighter chart-only export.",
    )
    return parser.parse_args()


def discover_metric_paths(inputs: list[str]) -> list[Path]:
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
                for suffix in KNOWN_METRIC_SUFFIXES:
                    paths.update(candidate.rglob(f"*{suffix}.json"))
            elif candidate.is_file() and is_metric_result_file(candidate):
                paths.add(candidate)
    return sorted(paths)


def has_glob(value: str) -> bool:
    return any(char in value for char in "*?[")


def is_metric_result_file(path: Path) -> bool:
    return path.suffix == ".json" and path.stem.endswith(KNOWN_METRIC_SUFFIXES)


def load_observations(
    paths: list[Path],
    *,
    series_key: str,
    selected_metric_ids: set[str],
) -> list[MetricObservation]:
    observations: list[MetricObservation] = []
    for path in paths:
        payload = load_json_object(path)
        source_metric = str(payload.get("metric") or "")
        graph = graph_name(payload, path)
        workflow = workflow_name(payload)
        llm = llm_name(payload)
        series = series_name(payload, path, series_key)
        weight = positive_float(payload.get("num_examples"), default=1.0)

        for spec in specs_for_source_metric(source_metric):
            if selected_metric_ids and spec.metric_id not in selected_metric_ids:
                continue
            value = metric_value(payload, spec)
            if value is None:
                continue
            observations.append(
                MetricObservation(
                    metric_id=spec.metric_id,
                    title=spec.title,
                    graph=graph,
                    series=series,
                    value=value,
                    weight=weight,
                    path=path,
                    workflow=workflow,
                    llm=llm,
                )
            )
    return observations


def load_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in metric file: {path}")
    return payload


def specs_for_source_metric(source_metric: str) -> tuple[MetricSpec, ...]:
    return tuple(spec for spec in METRIC_SPECS if spec.source_metric == source_metric)


def graph_name(payload: dict[str, Any], path: Path) -> str:
    value = payload.get("graph") or payload.get("dataset") or path.parent.name
    return readable_label(str(value))


def series_name(payload: dict[str, Any], path: Path, series_key: str) -> str:
    workflow = workflow_name(payload)
    model = llm_name(payload)
    if series_key == "workflow_llm":
        return f"{workflow} / {model}"
    if series_key == "workflow":
        return workflow
    if series_key == "experiment":
        experiment_id = str(payload.get("experiment_result_id") or path.stem)
        timestamp = timestamp_suffix(experiment_id)
        return f"{model} {timestamp}".strip()
    return model


def workflow_name(payload: dict[str, Any]) -> str:
    return str(payload.get("workflow") or "unknown-workflow")


def llm_name(payload: dict[str, Any]) -> str:
    return short_model_name(str(payload.get("llm_model") or "unknown-model"))


def short_model_name(model_id: str) -> str:
    model = model_id.split(":", maxsplit=1)[-1]
    model = model.split("/")[-1]
    return model or model_id


def timestamp_suffix(value: str) -> str:
    match = re.search(r"_(\d{8}_\d{6})$", value)
    return match.group(1) if match else ""


def readable_label(value: str) -> str:
    return value.replace("_", " ").replace("-", " ").strip().lower()


def metric_value(payload: dict[str, Any], spec: MetricSpec) -> float | None:
    value = as_float(payload.get(spec.mean_field))
    if value is not None:
        return value

    rows = payload.get("results")
    if not isinstance(rows, list):
        return None
    row_values = [
        row_value
        for row in rows
        if isinstance(row, dict)
        for row_value in [as_float(row.get(spec.row_field))]
        if row_value is not None
    ]
    if not row_values:
        return None
    return sum(row_values) / len(row_values)


def as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        return float(value)
    return None


def positive_float(value: Any, *, default: float) -> float:
    parsed = as_float(value)
    if parsed is None or parsed <= 0:
        return default
    return parsed


def aggregate_observations(observations: list[MetricObservation]) -> list[ChartData]:
    grouped: dict[tuple[str, str, str], list[MetricObservation]] = defaultdict(list)
    titles: dict[str, str] = {}
    for observation in observations:
        grouped[(observation.metric_id, observation.series, observation.graph)].append(
            observation
        )
        titles[observation.metric_id] = observation.title

    by_metric: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    counts_by_metric: dict[str, dict[tuple[str, str], int]] = defaultdict(dict)
    graphs_by_metric: dict[str, set[str]] = defaultdict(set)
    series_by_metric: dict[str, set[str]] = defaultdict(set)

    for (metric_id, series, graph), group in grouped.items():
        total_weight = sum(observation.weight for observation in group)
        value = (
            sum(observation.value * observation.weight for observation in group)
            / total_weight
        )
        by_metric[metric_id][(series, graph)] = value
        counts_by_metric[metric_id][(series, graph)] = len(group)
        graphs_by_metric[metric_id].add(graph)
        series_by_metric[metric_id].add(series)

    charts = []
    metric_order = [spec.metric_id for spec in METRIC_SPECS]
    for metric_id in metric_order:
        if metric_id not in by_metric:
            continue
        charts.append(
            ChartData(
                metric_id=metric_id,
                title=titles[metric_id],
                graphs=tuple(sorted(graphs_by_metric[metric_id], key=natural_sort_key)),
                series=tuple(sorted(series_by_metric[metric_id], key=natural_sort_key)),
                values=by_metric[metric_id],
                counts=counts_by_metric[metric_id],
            )
        )
    return charts


def natural_sort_key(value: str) -> list[object]:
    parts = re.split(r"(\d+)", value.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def resolve_out_dir(out_dir: Path | None, metric_paths: list[Path]) -> Path:
    if out_dir is not None:
        return out_dir
    return common_input_dir(metric_paths) / "metric_plots"


def common_input_dir(paths: list[Path]) -> Path:
    if not paths:
        return REPO_ROOT
    common = Path(os.path.commonpath([str(path) for path in paths]))
    return common if common.is_dir() else common.parent


def resolve_repo_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def write_comparison_plot_tree(
    *,
    metric_paths: list[Path],
    out_dir: Path,
    selected_metric_ids: set[str],
    title_prefix: str,
    max_value: float,
    show_title: bool = True,
) -> list[Path]:
    written: list[Path] = []
    by_llm_observations = load_observations(
        metric_paths,
        series_key="workflow",
        selected_metric_ids=selected_metric_ids,
    )
    written.extend(
        write_grouped_chart_sets(
            observations=by_llm_observations,
            group_field="llm",
            out_dir=out_dir / "llm",
            title_prefix=title_prefix,
            max_value=max_value,
            show_title=show_title,
            combined_metric_ids=COMBINED_DOMAIN_METRIC_IDS,
        )
    )

    by_workflow_observations = load_observations(
        metric_paths,
        series_key="llm",
        selected_metric_ids=selected_metric_ids,
    )
    written.extend(
        write_grouped_chart_sets(
            observations=by_workflow_observations,
            group_field="workflow",
            out_dir=out_dir / "workflow",
            title_prefix=title_prefix,
            max_value=max_value,
            show_title=show_title,
        )
    )
    return written


def write_grouped_chart_sets(
    *,
    observations: list[MetricObservation],
    group_field: str,
    out_dir: Path,
    title_prefix: str,
    max_value: float,
    show_title: bool = True,
    combined_metric_ids: tuple[str, ...] = (),
) -> list[Path]:
    grouped: dict[str, list[MetricObservation]] = defaultdict(list)
    for observation in observations:
        value = str(getattr(observation, group_field) or "unknown")
        grouped[value].append(observation)

    written: list[Path] = []
    for value in sorted(grouped, key=natural_sort_key):
        written.extend(
            write_chart_set(
                charts=aggregate_observations(grouped[value]),
                out_dir=out_dir / safe_path_part(value),
                title_prefix=title_prefix,
                max_value=max_value,
                show_title=show_title,
                combined_metric_ids=combined_metric_ids,
            )
        )
    return written


def write_chart_set(
    *,
    charts: list[ChartData],
    out_dir: Path,
    title_prefix: str,
    max_value: float,
    show_title: bool = True,
    combined_metric_ids: tuple[str, ...] = (),
) -> list[Path]:
    written: list[Path] = []
    for chart in charts:
        output_path = out_dir / f"{chart.metric_id}_by_graph.png"
        write_radar_png(
            chart=chart,
            output_path=output_path,
            title_prefix=title_prefix,
            max_value=max_value,
            show_title=show_title,
        )
        written.append(output_path)
    if combined_metric_ids:
        combined_path = out_dir / "core_metrics_by_graph.png"
        wrote_combined = write_combined_radar_png(
            charts=charts,
            metric_ids=combined_metric_ids,
            output_path=combined_path,
            title_prefix=title_prefix,
            max_value=max_value,
            show_title=show_title,
        )
        if wrote_combined:
            written.append(combined_path)
    return written


def write_radar_png(
    *,
    chart: ChartData,
    output_path: Path,
    title_prefix: str,
    max_value: float,
    show_title: bool = True,
) -> None:
    if max_value <= 0:
        raise ValueError("--max-value must be greater than zero.")
    if not chart.graphs:
        return

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(9.6, 6.4), facecolor="white")
    ax = fig.add_subplot(111, polar=True, facecolor="white")
    handles, labels = plot_radar_axes(
        ax,
        chart=chart,
        title_prefix=title_prefix,
        max_value=max_value,
        show_title=show_title,
    )
    ax.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=min(4, max(1, len(chart.series))),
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


def write_combined_radar_png(
    *,
    charts: list[ChartData],
    metric_ids: tuple[str, ...],
    output_path: Path,
    title_prefix: str,
    max_value: float,
    show_title: bool = True,
) -> bool:
    if max_value <= 0:
        raise ValueError("--max-value must be greater than zero.")

    chart_by_metric = {chart.metric_id: chart for chart in charts}
    selected_charts = [
        chart_by_metric[metric_id]
        for metric_id in metric_ids
        if metric_id in chart_by_metric and chart_by_metric[metric_id].graphs
    ]
    if len(selected_charts) != len(metric_ids):
        return False

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1,
        len(selected_charts),
        figsize=(19.2, 6.4),
        subplot_kw={"polar": True},
        facecolor="white",
    )
    handles: list[Any] = []
    labels: list[str] = []
    for ax, chart in zip(axes, selected_charts, strict=True):
        current_handles, current_labels = plot_radar_axes(
            ax,
            chart=chart,
            title_prefix=title_prefix,
            max_value=max_value,
            show_title=show_title,
            compact=True,
            title_context=False,
        )
        if not handles:
            handles = current_handles
            labels = current_labels

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=min(4, max(1, len(labels))),
        frameon=True,
        fancybox=False,
        edgecolor="#777777",
        facecolor="white",
        fontsize=12,
        prop={"weight": "normal", "size": 12},
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1), pad=1.2, w_pad=3.0)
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


def plot_radar_axes(
    ax: Any,
    *,
    chart: ChartData,
    title_prefix: str,
    max_value: float,
    show_title: bool,
    compact: bool = False,
    title_context: bool = True,
) -> tuple[list[Any], list[str]]:
    import numpy as np

    axis_count = len(chart.graphs)
    angles = np.linspace(0, 2 * np.pi, axis_count, endpoint=False).tolist()
    closed_angles = [*angles, angles[0]]
    color_by_series = {
        series: series_color(series, index) for index, series in enumerate(chart.series)
    }

    ax.set_facecolor("white")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.xaxis.set_zorder(20)
    ax.yaxis.set_zorder(20)

    ax.set_ylim(0, max_value)
    tick_values = [max_value * level for level in [0.2, 0.4, 0.6, 0.8, 1.0]]
    ax.set_yticks(tick_values)
    ax.set_yticklabels(
        [f"{value:.1f}" for value in tick_values],
        fontsize=10 if compact else 11,
    )
    apply_label_background(ax.get_yticklabels(), alpha=0.6, pad=1.4)
    ax.set_rlabel_position(0)

    axis_labels = ["\n".join(split_label(graph)) for graph in chart.graphs]
    ax.set_xticks(angles)
    ax.set_xticklabels(axis_labels, fontsize=14 if compact else 12)
    for label in ax.get_xticklabels():
        label.set_linespacing(1.15)
    apply_label_background(ax.get_xticklabels(), alpha=0.6, pad=2.0)
    ax.tick_params(axis="x", pad=10 if compact else 12)
    ax.spines["polar"].set_visible(False)
    ax.grid(False)

    draw_polygon_grid(ax, angles, max_value=max_value)
    for angle in angles:
        ax.plot([angle, angle], [0, max_value], color="#777777", linewidth=0.8, zorder=1)

    handles: list[Any] = []
    labels: list[str] = []
    for series in chart.series:
        color = color_by_series[series]
        values = [
            max(0.0, min(chart.values.get((series, graph), 0.0), max_value))
            for graph in chart.graphs
        ]
        closed_values = [*values, values[0]]
        (line,) = ax.plot(
            closed_angles,
            closed_values,
            color=color,
            linewidth=1.8,
            marker="o",
            markersize=3,
            label=display_series_label(series),
            zorder=3,
        )
        ax.fill(closed_angles, closed_values, color=color, alpha=0.12, zorder=2)
        handles.append(line)
        labels.append(display_series_label(series))

    title = (
        domain_chart_title(
            chart,
            title_prefix=title_prefix,
            include_context=title_context,
        )
        if show_title
        else None
    )
    if title:
        ax.set_title(
            title,
            fontsize=14 if compact else 15,
            fontweight="bold",
            linespacing=1.05,
            pad=44 if compact else 48,
        )
    return handles, labels


def safe_path_part(value: str) -> str:
    path_part = re.sub(r"[^a-z0-9_.-]+", "-", value.strip().lower())
    return path_part.strip("-") or "unknown"


def series_color(series: str, index: int) -> str:
    return SERIES_COLOR_OVERRIDES.get(series, COLORS[index % len(COLORS)])


def display_series_label(label: str) -> str:
    return {
        "single_llm": "Single LLM",
        "veri_cypher": "VeriCypher",
        "veri_cypher_no_entity_check": "VeriCypher\n(no entity check)",
    }.get(label, label)


def domain_chart_title(
    chart: ChartData,
    *,
    title_prefix: str,
    include_context: bool = True,
) -> str | None:
    metric_labels = {
        "executable": "Executables",
        "execution_accuracy": "Execution Accuracy",
        "provenance_subgraph_jaccard_similarity": "Mean PSJS",
        "answer_exact_match_norm": "Mean Norm. Answer Exact Match",
        "answer_cell_f1_norm": "Mean Norm. Answer Cell F1",
        "answer_row_f1_norm": "Mean Norm. Answer Row F1",
        "answer_set_f1_norm": "Mean Norm. Answer Set F1",
        "llm_answer_judge": "Mean LLM Answer Judge",
    }
    metric_label = metric_labels.get(chart.metric_id)
    if metric_label is None:
        return None
    title = metric_label if not include_context else f"{metric_label}\nacross domains"
    if title_prefix:
        return f"{title_prefix} {title}"
    return title


def draw_polygon_grid(ax: Any, angles: list[float], *, max_value: float) -> None:
    for level in [0.2, 0.4, 0.6, 0.8, 1.0]:
        radius = max_value * level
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


def split_label(label: str) -> list[str]:
    if label == "flight accident":
        return ["flight", "accident"]
    parts = label.split()
    if len(parts) <= 1:
        return [label]
    if len(label) <= 16:
        return [label]
    midpoint = math.ceil(len(parts) / 2)
    return [" ".join(parts[:midpoint]), " ".join(parts[midpoint:])]


if __name__ == "__main__":
    main()
