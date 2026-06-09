"""Draw radar charts from saved metric result JSON files.

The script writes one SVG per metric score and aggregates repeated runs by graph/dataset. It is dependency-free and renders SVG directly.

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
from html import escape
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
    "_executable",
    "_execution_accuracy",
    "_provenance_subgraph_jaccard_similarity",
)

COLORS = (
    "#8e5bb5",
    "#3aa889",
    "#2f7fa8",
    "#d9732e",
    "#c84e62",
    "#6f8f3a",
    "#b65a9b",
    "#4c6fb3",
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
            "Draw one radar SVG per metric score from saved experiment metric JSONs, "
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
        help="Hide the metric title inside the SVG for a tighter chart-only export.",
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
) -> list[Path]:
    written: list[Path] = []
    for chart in charts:
        output_path = out_dir / f"{chart.metric_id}_by_graph.svg"
        write_radar_svg(
            chart=chart,
            output_path=output_path,
            title_prefix=title_prefix,
            max_value=max_value,
            show_title=show_title,
        )
        written.append(output_path)
    return written


def safe_path_part(value: str) -> str:
    path_part = re.sub(r"[^a-z0-9_.-]+", "-", value.strip().lower())
    return path_part.strip("-") or "unknown"


def write_radar_svg(
    *,
    chart: ChartData,
    output_path: Path,
    title_prefix: str,
    max_value: float,
    show_title: bool = True,
) -> None:
    if max_value <= 0:
        raise ValueError("--max-value must be greater than zero.")

    width = 980
    height = 760
    center_x = width / 2
    center_y = 370
    radius = 220
    title = f"{title_prefix} {chart.title} by Graph".strip()
    angles = radar_angles(len(chart.graphs))
    color_by_series = {
        series: COLORS[index % len(COLORS)] for index, series in enumerate(chart.series)
    }

    svg: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: Inter, -apple-system, BlinkMacSystemFont, "
        "'Segoe UI', sans-serif; fill: #101418; }",
        ".title { font-size: 25px; font-weight: 800; }",
        ".axis-label { font-size: 21px; font-weight: 700; }",
        ".grid-label { font-size: 16px; fill: #5f666e; }",
        ".legend { font-size: 18px; font-weight: 650; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    if show_title:
        svg.append(svg_text(center_x, 36, title, class_name="title", anchor="middle"))
    svg.extend(draw_grid(center_x, center_y, radius, angles, max_value))
    svg.extend(draw_axes(center_x, center_y, radius, angles, chart.graphs))

    for series in chart.series:
        color = color_by_series[series]
        points = series_points(
            chart=chart,
            series=series,
            center_x=center_x,
            center_y=center_y,
            radius=radius,
            angles=angles,
            max_value=max_value,
        )
        if not points:
            continue
        svg.extend(draw_series(points=points, color=color, closed=len(points) >= 3))

    svg.extend(
        draw_legend(
            series=chart.series,
            color_by_series=color_by_series,
            left=78,
            top=700,
            width=840,
        )
    )
    svg.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def radar_angles(count: int) -> tuple[float, ...]:
    if count <= 0:
        return ()
    if count == 1:
        return (-math.pi / 2,)
    if count == 2:
        return (-math.pi / 2, math.pi / 2)
    return tuple(-math.pi / 2 + 2 * math.pi * index / count for index in range(count))


def draw_grid(
    center_x: float,
    center_y: float,
    radius: float,
    angles: tuple[float, ...],
    max_value: float,
) -> list[str]:
    svg: list[str] = []
    levels = (0.2, 0.4, 0.6, 0.8, 1.0)
    for level in levels:
        level_radius = radius * level
        if len(angles) >= 3:
            ring_points = [
                polar_point(center_x, center_y, level_radius, angle) for angle in angles
            ]
            svg.append(
                svg_polyline(
                    ring_points,
                    stroke="#707780",
                    stroke_width=1.2,
                    fill="none",
                    dasharray="4 4",
                    closed=True,
                )
            )
        else:
            svg.append(
                f'<circle cx="{center_x:.2f}" cy="{center_y:.2f}" '
                f'r="{level_radius:.2f}" fill="none" stroke="#707780" '
                'stroke-width="1.2" stroke-dasharray="4 4"/>'
            )

        label_value = level * max_value
        label_point = polar_point(center_x, center_y, level_radius, -math.pi / 2)
        svg.append(
            svg_text(
                label_point[0] - 8,
                label_point[1] + 5,
                f"{label_value:.1f}",
                class_name="grid-label",
                anchor="end",
            )
        )
    return svg


def draw_axes(
    center_x: float,
    center_y: float,
    radius: float,
    angles: tuple[float, ...],
    graphs: tuple[str, ...],
) -> list[str]:
    svg: list[str] = []
    for angle, graph in zip(angles, graphs, strict=True):
        end_x, end_y = polar_point(center_x, center_y, radius, angle)
        svg.append(
            f'<line x1="{center_x:.2f}" y1="{center_y:.2f}" '
            f'x2="{end_x:.2f}" y2="{end_y:.2f}" stroke="#626a73" '
            'stroke-width="1.15"/>'
        )
        label_x, label_y = polar_point(center_x, center_y, radius + 55, angle)
        anchor = label_anchor(angle)
        lines = split_label(graph)
        line_height = 25
        start_y = label_y - (len(lines) - 1) * line_height / 2
        for index, line in enumerate(lines):
            svg.append(
                svg_text(
                    label_x,
                    start_y + index * line_height,
                    line,
                    class_name="axis-label",
                    anchor=anchor,
                )
            )
    return svg


def series_points(
    *,
    chart: ChartData,
    series: str,
    center_x: float,
    center_y: float,
    radius: float,
    angles: tuple[float, ...],
    max_value: float,
) -> list[tuple[float, float]]:
    points = []
    for angle, graph in zip(angles, chart.graphs, strict=True):
        value = chart.values.get((series, graph))
        if value is None:
            continue
        normalized = max(0.0, min(value / max_value, 1.0))
        points.append(polar_point(center_x, center_y, radius * normalized, angle))
    return points


def draw_series(
    *,
    points: list[tuple[float, float]],
    color: str,
    closed: bool,
) -> list[str]:
    svg = []
    if len(points) >= 3 and closed:
        svg.append(
            svg_polyline(
                points,
                stroke=color,
                stroke_width=4,
                fill=color,
                fill_opacity=0.13,
                closed=True,
            )
        )
    elif len(points) >= 2:
        svg.append(
            svg_polyline(
                points,
                stroke=color,
                stroke_width=4,
                fill="none",
                closed=False,
            )
        )
    for x, y in points:
        svg.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.5" '
            f'fill="#ffffff" stroke="{color}" stroke-width="3"/>'
        )
    return svg


def draw_legend(
    *,
    series: tuple[str, ...],
    color_by_series: dict[str, str],
    left: float,
    top: float,
    width: float,
) -> list[str]:
    svg: list[str] = []
    column_width = 300
    columns = max(1, min(3, int(width // column_width)))
    row_height = 34
    for index, label in enumerate(series):
        row = index // columns
        column = index % columns
        x = left + column * column_width
        y = top + row * row_height
        color = color_by_series[label]
        svg.append(
            f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x + 48:.2f}" y2="{y:.2f}" '
            f'stroke="{color}" stroke-width="6" stroke-linecap="round"/>'
        )
        svg.append(
            f'<circle cx="{x + 24:.2f}" cy="{y:.2f}" r="5.5" '
            f'fill="#ffffff" stroke="{color}" stroke-width="3"/>'
        )
        svg.append(svg_text(x + 64, y + 7, label, class_name="legend"))
    return svg


def polar_point(
    center_x: float,
    center_y: float,
    radius: float,
    angle: float,
) -> tuple[float, float]:
    return center_x + radius * math.cos(angle), center_y + radius * math.sin(angle)


def label_anchor(angle: float) -> str:
    x_direction = math.cos(angle)
    if x_direction > 0.25:
        return "start"
    if x_direction < -0.25:
        return "end"
    return "middle"


def split_label(label: str) -> list[str]:
    parts = label.split()
    if len(parts) <= 1:
        return [label]
    if len(label) <= 16:
        return [label]
    midpoint = math.ceil(len(parts) / 2)
    return [" ".join(parts[:midpoint]), " ".join(parts[midpoint:])]


def svg_polyline(
    points: list[tuple[float, float]],
    *,
    stroke: str,
    stroke_width: float,
    fill: str,
    closed: bool,
    dasharray: str | None = None,
    fill_opacity: float | None = None,
) -> str:
    if closed:
        point_text = " ".join(f"{x:.2f},{y:.2f}" for x, y in [*points, points[0]])
    else:
        point_text = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    attrs = [
        f'points="{point_text}"',
        f'stroke="{stroke}"',
        f'stroke-width="{stroke_width}"',
        f'fill="{fill}"',
    ]
    if dasharray:
        attrs.append(f'stroke-dasharray="{dasharray}"')
    if fill_opacity is not None:
        attrs.append(f'fill-opacity="{fill_opacity}"')
    return f"<polyline {' '.join(attrs)}/>"


def svg_text(
    x: float,
    y: float,
    text: str,
    *,
    class_name: str | None = None,
    anchor: str | None = None,
) -> str:
    attrs = [f'x="{x:.2f}"', f'y="{y:.2f}"']
    if class_name:
        attrs.append(f'class="{class_name}"')
    if anchor:
        attrs.append(f'text-anchor="{anchor}"')
    return f"<text {' '.join(attrs)}>{escape(text)}</text>"


if __name__ == "__main__":
    main()
