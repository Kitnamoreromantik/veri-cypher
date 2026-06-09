"""Draw SVG charts for error-analysis JSON reports.

The script is dependency-free: it writes SVG directly instead of requiring
matplotlib. By default it writes one SVG per input report and, when more than
one report is found, a combined comparison chart.

Examples:
  uv run python app/error_analysis/plot_reports.py \
    experimental_results/CypherBench_parallel/error_analysis

  uv run python app/error_analysis/plot_reports.py \
    experimental_results/CypherBench_parallel/error_analysis \
    --value percent --combined-only

For manual row-label fixes, use --label-map with a JSON object. Keys can be the report_id or file stem.

Example:
{
  "error_analysis_single_llm_qwen-qwen3-coder-next_20260604_020235": "single_llm\nqwen/qwen3-coder-next\ninitial run",
  "error_analysis_single_llm_qwen-qwen3-coder-next_20260604_023836": "single_llm\nqwen/qwen3-coder-next\nrerun"
}
Then run:
uv run python app/error_analysis/plot_reports.py \
  experimental_results/CypherBench_parallel/error_analysis \
  --label-map path/to/labels.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from dataclasses import replace
import glob
from html import escape
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = REPO_ROOT / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from error_analysis.taxonomy import ERROR_CATEGORIES  # noqa: E402

COLORS = {
    "Syntax Error": "#e15759",
    "Wrong Ent/Rel/Property type": "#4e79a7",
    "Reversed Direction": "#1f9ac6",
    "Entity Linking": "#59a14f",
    "Schema Violation": "#b07aa1",
    "Pattern Not Aligned with Question": "#f28e2b",
    "Incorrect Grouping": "#9c755f",
    "Incorrect Filtering": "#6b4c9a",
    "Results Not Aligned with Question": "#edc948",
    "Incorrect Deduplication": "#8cd17d",
}


@dataclass(frozen=True)
class PlotRow:
    name: str
    counts: dict[str, float]
    percents: dict[str, float]
    num_examples: int
    num_incorrect: int
    num_needs_review: int
    graphs: tuple[str, ...]


@dataclass(frozen=True)
class ReportPlotData:
    path: Path
    report_id: str
    rows: tuple[PlotRow, ...]


def main() -> None:
    args = parse_args()
    if args.combined_only and args.per_file_only:
        raise SystemExit("--combined-only and --per-file-only are mutually exclusive.")
    report_paths = discover_report_paths(args.inputs)
    if not report_paths:
        raise SystemExit("No error-analysis report JSON files found.")

    label_map = load_label_map(args.label_map)
    reports = [apply_label_map(load_report(path), label_map) for path in report_paths]
    out_dir = resolve_out_dir(args.out_dir, report_paths)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    if not args.combined_only:
        for report in reports:
            output_path = out_dir / f"{report.path.stem}.svg"
            write_svg(
                rows=list(report.rows),
                output_path=output_path,
                title=report_title(report),
                value_mode=args.value,
            )
            written.append(output_path)

    if not args.per_file_only and (len(reports) > 1 or args.combined_only):
        combined_rows = [row for report in reports for row in report.rows]
        output_path = out_dir / args.comparison_name
        write_svg(
            rows=combined_rows,
            output_path=output_path,
            title=args.title or "Error Type Distribution Across Experiments",
            value_mode=args.value,
        )
        written.append(output_path)

    for path in written:
        print(f"Wrote plot: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw SVG stacked-bar charts from error-analysis JSON reports."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Error-analysis report JSON files, directories, or glob patterns.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Output directory. Default: <first input directory>/plots.",
    )
    parser.add_argument(
        "--value",
        choices=("count", "percent"),
        default="count",
        help="Plot raw label counts or percent of incorrect examples.",
    )
    parser.add_argument(
        "--combined-only",
        action="store_true",
        help="Write only the combined comparison SVG.",
    )
    parser.add_argument(
        "--per-file-only",
        action="store_true",
        help="Write only one SVG per report, no combined comparison SVG.",
    )
    parser.add_argument(
        "--comparison-name",
        default="error_analysis_comparison.svg",
        help="Filename for the combined comparison SVG.",
    )
    parser.add_argument(
        "--title",
        help="Custom title for the combined chart.",
    )
    parser.add_argument(
        "--label-map",
        type=Path,
        help=(
            "Optional JSON mapping report_id, file stem, or current row label to "
            "manual display labels."
        ),
    )
    return parser.parse_args()


def discover_report_paths(inputs: list[str]) -> list[Path]:
    paths: set[Path] = set()
    for raw_input in inputs:
        candidates = (
            [Path(path) for path in glob.glob(raw_input)] if has_glob(raw_input) else []
        )
        if not candidates:
            candidates = [Path(raw_input)]
        for candidate in candidates:
            if candidate.is_dir():
                paths.update(candidate.glob("error_analysis_*.json"))
                single_report = candidate / "error_distribution_report.json"
                if single_report.is_file():
                    paths.add(single_report)
            elif candidate.is_file() and is_error_analysis_report(candidate):
                paths.add(candidate)
    return sorted(paths)


def has_glob(value: str) -> bool:
    return any(char in value for char in "*?[")


def is_error_analysis_report(path: Path) -> bool:
    return path.suffix == ".json" and (
        path.stem.startswith("error_analysis_")
        or path.stem == "error_distribution_report"
    )


def resolve_out_dir(out_dir: Path | None, report_paths: list[Path]) -> Path:
    if out_dir is not None:
        return out_dir
    return report_paths[0].parent / "plots"


def load_report(path: Path) -> ReportPlotData:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    report_id = str(payload.get("report_id") or path.stem)
    summary = payload.get("summary")
    if not isinstance(summary, list):
        raise ValueError(f"Report has no summary list: {path}")
    rows = tuple(summary_to_plot_rows(summary))
    return ReportPlotData(path=path, report_id=report_id, rows=rows)


def load_label_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in label map: {path}")
    return {str(key): str(value) for key, value in payload.items()}


def apply_label_map(
    report: ReportPlotData,
    label_map: dict[str, str],
) -> ReportPlotData:
    if not label_map:
        return report
    mapped_rows = []
    for row in report.rows:
        mapped_name = (
            label_map.get(report.report_id)
            or label_map.get(report.path.stem)
            or label_map.get(row.name)
        )
        mapped_rows.append(replace(row, name=mapped_name) if mapped_name else row)
    return replace(report, rows=tuple(mapped_rows))


def summary_to_plot_rows(summary: list[dict[str, Any]]) -> list[PlotRow]:
    by_experiment: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in summary:
        if isinstance(row, dict):
            by_experiment[str(row.get("experiment_result_id") or "experiment")].append(
                row
            )

    plot_rows: list[PlotRow] = []
    for experiment_id, rows in by_experiment.items():
        first = rows[0]
        counts = {label: 0.0 for label in ERROR_CATEGORIES}
        percents = {label: 0.0 for label in ERROR_CATEGORIES}
        for row in rows:
            label = row.get("label")
            if label not in counts:
                continue
            counts[label] = float(row.get("count") or 0)
            percents[label] = float(row.get("percent_of_incorrect") or 0)

        graphs = first.get("graphs")
        if isinstance(graphs, list):
            graph_names = tuple(str(graph) for graph in graphs)
        else:
            graph_names = tuple(
                part.strip()
                for part in str(first.get("graph") or "").split(",")
                if part.strip()
            )

        workflow = str(first.get("workflow") or "")
        llm_model = str(first.get("llm_model") or "")
        plot_rows.append(
            PlotRow(
                name=display_name(
                    experiment_id=experiment_id,
                    workflow=workflow,
                    llm_model=llm_model,
                ),
                counts=counts,
                percents=percents,
                num_examples=int(first.get("num_examples") or 0),
                num_incorrect=int(first.get("num_incorrect") or 0),
                num_needs_review=int(first.get("num_needs_review") or 0),
                graphs=graph_names,
            )
        )
    return plot_rows


def display_name(
    *,
    experiment_id: str,
    workflow: str,
    llm_model: str,
) -> str:
    model = llm_model.split(":", maxsplit=1)[-1] if llm_model else "unknown-model"
    timestamp_match = re.search(r"_(\d{8}_\d{6})$", experiment_id)
    timestamp = timestamp_match.group(1) if timestamp_match else ""
    parts = [
        part for part in (workflow or "unknown-workflow", model, timestamp) if part
    ]
    return "\n".join(parts)


def report_title(report: ReportPlotData) -> str:
    if len(report.rows) == 1:
        return report.rows[0].name.replace(chr(10), " / ")
    return report.report_id


def write_svg(
    *,
    rows: list[PlotRow],
    output_path: Path,
    title: str,
    value_mode: str,
) -> None:
    width = 1440
    left_margin = 360
    right_margin = 36
    chart_width = width - left_margin - right_margin
    chart_top = 32
    bar_height = 34
    row_gap = 42
    row_step = bar_height + row_gap
    legend_top = chart_top + max(1, len(rows)) * row_step + 28
    legend_height = 104
    height = legend_top + legend_height + 22

    values_by_row = [
        row.percents if value_mode == "percent" else row.counts for row in rows
    ]
    max_total = max((sum(values.values()) for values in values_by_row), default=0)
    if max_total <= 0:
        max_total = 1

    svg: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: Inter, -apple-system, BlinkMacSystemFont, "
        "'Segoe UI', sans-serif; fill: #15171a; }",
        ".legend { font-size: 14px; }",
        ".row-label { font-size: 14px; font-weight: 600; dominant-baseline: middle; }",
        ".bar-value { font-size: 15px; font-weight: 700; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    svg.extend(
        draw_y_axis(
            left_margin=left_margin,
            chart_top=chart_top,
            row_count=len(rows),
            row_step=row_step,
            bar_height=bar_height,
        )
    )

    for index, row in enumerate(rows):
        y = chart_top + index * row_step
        values = row.percents if value_mode == "percent" else row.counts
        svg.extend(
            draw_row(
                row=row,
                values=values,
                y=y,
                left_margin=left_margin,
                chart_width=chart_width,
                max_total=max_total,
                bar_height=bar_height,
                value_mode=value_mode,
            )
        )

    svg.extend(
        draw_legend(
            legend_top=legend_top,
            legend_left=left_margin,
            chart_width=chart_width,
        )
    )
    svg.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def draw_legend(*, legend_top: int, legend_left: int, chart_width: int) -> list[str]:
    left = legend_left
    column_width = chart_width / 4
    item_height = 28
    swatch_size = 14
    svg = []
    for idx, label in enumerate(ERROR_CATEGORIES):
        column = idx % 4
        row = idx // 4
        x = left + column * column_width
        y = legend_top + row * item_height
        svg.append(
            f'<rect x="{x}" y="{y - swatch_size + 3}" width="{swatch_size * 1.8}" '
            f'height="{swatch_size}" fill="{COLORS[label]}"/>'
        )
        svg.append(svg_text(x + 36, y, sentence_case_label(label), class_name="legend"))
    return svg


def draw_y_axis(
    *,
    left_margin: int,
    chart_top: int,
    row_count: int,
    row_step: int,
    bar_height: int,
) -> list[str]:
    if row_count <= 0:
        return []
    axis_top = chart_top - 10
    axis_bottom = chart_top + (row_count - 1) * row_step + bar_height + 10
    svg = [
        f'<line x1="{left_margin}" y1="{axis_top}" '
        f'x2="{left_margin}" y2="{axis_bottom}" '
        'stroke="#777d83" stroke-width="1.5"/>'
    ]
    for index in range(row_count):
        center_y = chart_top + index * row_step + bar_height / 2
        svg.append(
            f'<line x1="{left_margin - 8}" y1="{center_y:.2f}" '
            f'x2="{left_margin}" y2="{center_y:.2f}" '
            'stroke="#777d83" stroke-width="1.5"/>'
        )
    return svg


def draw_row(
    *,
    row: PlotRow,
    values: dict[str, float],
    y: int,
    left_margin: int,
    chart_width: int,
    max_total: float,
    bar_height: int,
    value_mode: str,
) -> list[str]:
    svg: list[str] = []
    row_label_lines = row.name.split("\n")
    line_step = 18
    shown_lines = row_label_lines[:3]
    label_center_y = y + bar_height / 2
    first_line_y = label_center_y - ((len(shown_lines) - 1) * line_step) / 2
    for idx, line in enumerate(shown_lines):
        svg.append(
            svg_text(
                left_margin - 18,
                first_line_y + idx * 18,
                line,
                class_name="row-label",
                anchor="end",
            )
        )

    x = left_margin
    total_width = 0.0
    for label in ERROR_CATEGORIES:
        value = values.get(label, 0)
        if value <= 0:
            continue
        segment_width = value / max_total * chart_width
        total_width += segment_width
        svg.append(
            f'<rect x="{x:.2f}" y="{y}" width="{segment_width:.2f}" '
            f'height="{bar_height}" fill="{COLORS[label]}"/>'
        )
        if segment_width >= 30:
            svg.append(
                svg_text(
                    x + segment_width / 2,
                    y + bar_height / 2 + 5,
                    format_value(value, value_mode),
                    class_name="bar-value",
                    anchor="middle",
                    fill=contrast_color(COLORS[label]),
                )
            )
        x += segment_width

    if total_width == 0:
        svg.append(
            f'<rect x="{left_margin}" y="{y}" width="{chart_width * 0.02:.2f}" '
            f'height="{bar_height}" fill="#c7ccd1"/>'
        )

    return svg


def svg_text(
    x: float,
    y: float,
    text: str,
    *,
    class_name: str | None = None,
    anchor: str | None = None,
    fill: str | None = None,
) -> str:
    attrs = [f'x="{x:.2f}"', f'y="{y:.2f}"']
    if class_name:
        attrs.append(f'class="{class_name}"')
    if anchor:
        attrs.append(f'text-anchor="{anchor}"')
    if fill:
        attrs.append(f'style="fill: {fill}"')
    return f"<text {' '.join(attrs)}>{escape(text)}</text>"


def format_value(value: float, value_mode: str) -> str:
    if value_mode == "percent":
        return f"{value:.0f}%"
    return str(int(value)) if value.is_integer() else f"{value:.1f}"


def sentence_case_label(label: str) -> str:
    if not label:
        return label
    return label[:1].upper() + label[1:].lower()


def contrast_color(hex_color: str) -> str:
    color = hex_color.lstrip("#")
    r, g, b = (int(color[i : i + 2], 16) for i in (0, 2, 4))
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    return "#111827" if luminance > 0.62 else "#ffffff"


if __name__ == "__main__":
    main()
