"""Draw charts for error-analysis JSON reports.

By default the script writes one composite PNG per LLM. Each PNG groups graph
error-distribution bars under workflow headers.

Examples:
  uv run python app/error_analysis/plot_reports.py \
    experimental_results/CypherBench_parallel/error_analysis

  uv run python app/error_analysis/plot_reports.py \
    experimental_results/CypherBench_parallel/error_analysis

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
    graph: str
    workflow: str
    llm_model: str
    report_id: str


@dataclass(frozen=True)
class ReportPlotData:
    path: Path
    report_id: str
    rows: tuple[PlotRow, ...]
    graph_rows: tuple[PlotRow, ...]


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
    if args.per_file_only:
        for report in reports:
            output_path = out_dir / f"{report.path.stem}.svg"
            write_svg(
                rows=list(report.rows),
                output_path=output_path,
                title=report_title(report),
                value_mode=args.value,
            )
            written.append(output_path)

    if not args.per_file_only:
        combined_rows = filter_rows_by_llm(
            [row for report in reports for row in report.graph_rows],
            args.llm,
        )
        written.extend(
            write_llm_comparison_pngs(
                rows=combined_rows,
                out_dir=out_dir,
                comparison_name=args.comparison_name,
                title=args.title or "Error Type Distribution Across Experiments",
            )
        )

    for path in written:
        print(f"Wrote plot: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw error-analysis plots from JSON reports."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Error-analysis report JSON files, directories, or glob patterns.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Output directory. Default: <first input directory>/composite_plots.",
    )
    parser.add_argument(
        "--value",
        choices=("count", "percent"),
        default="count",
        help=(
            "Per-file SVG value mode. Composite PNGs always use raw label counts."
        ),
    )
    parser.add_argument(
        "--combined-only",
        action="store_true",
        help="Deprecated alias for the default composite-PNG behavior.",
    )
    parser.add_argument(
        "--per-file-only",
        action="store_true",
        help="Write only one legacy SVG per report, no composite PNGs.",
    )
    parser.add_argument(
        "--comparison-name",
        default="error_analysis_comparison.png",
        help="Base filename for composite comparison PNGs.",
    )
    parser.add_argument(
        "--title",
        help="Custom title for the combined chart.",
    )
    parser.add_argument(
        "--llm",
        action="append",
        help=(
            "Optional LLM/model filter. Can be repeated. Matches raw model id, "
            "display model id, or sanitized filename fragment."
        ),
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
    return report_paths[0].parent / "composite_plots"


def load_report(path: Path) -> ReportPlotData:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    report_id = str(payload.get("report_id") or path.stem)
    summary = payload.get("summary")
    if not isinstance(summary, list):
        raise ValueError(f"Report has no summary list: {path}")
    rows = tuple(summary_to_plot_rows(summary))
    graph_rows = tuple(examples_to_graph_plot_rows(payload, report_id=report_id))
    return ReportPlotData(
        path=path,
        report_id=report_id,
        rows=rows,
        graph_rows=graph_rows or rows,
    )


def filter_rows_by_llm(rows: list[PlotRow], filters: list[str] | None) -> list[PlotRow]:
    if not filters:
        return rows
    normalized_filters = {
        normalized
        for value in filters
        for normalized in (normalize_filter(value), normalize_filter(safe_path_part(value)))
    }
    return [
        row
        for row in rows
        if model_filter_keys(row.llm_model) & normalized_filters
    ]


def normalize_filter(value: str) -> str:
    return value.strip().lower()


def model_filter_keys(llm_model: str) -> set[str]:
    display_name = display_model_name(llm_model)
    return {
        normalize_filter(llm_model),
        normalize_filter(display_name),
        normalize_filter(safe_path_part(llm_model)),
        normalize_filter(safe_path_part(display_name)),
    }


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
    mapped_graph_rows = []
    for row in report.graph_rows:
        mapped_name = label_map.get(row.name)
        mapped_graph_rows.append(
            replace(row, name=mapped_name) if mapped_name else row
        )
    return replace(report, rows=tuple(mapped_rows), graph_rows=tuple(mapped_graph_rows))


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
                graph=", ".join(graph_names) if graph_names else "unknown-graph",
                workflow=workflow,
                llm_model=llm_model,
                report_id=experiment_id,
            )
        )
    return plot_rows


def examples_to_graph_plot_rows(
    payload: dict[str, Any],
    *,
    report_id: str,
) -> list[PlotRow]:
    examples = payload.get("examples")
    if not isinstance(examples, list):
        return []

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for example in examples:
        if not isinstance(example, dict):
            continue
        graph = str(example.get("graph") or "unknown-graph")
        workflow = str(example.get("workflow") or "unknown-workflow")
        llm_model = str(example.get("llm_model") or "unknown-model")
        grouped[(llm_model, workflow, graph)].append(example)

    plot_rows: list[PlotRow] = []
    for (llm_model, workflow, graph), examples_in_group in sorted(
        grouped.items(),
        key=lambda item: (
            natural_sort_key(item[0][0]),
            natural_sort_key(item[0][1]),
            natural_sort_key(item[0][2]),
        ),
    ):
        counts = {label: 0.0 for label in ERROR_CATEGORIES}
        incorrect_examples = [
            example for example in examples_in_group if not bool(example.get("correct"))
        ]
        for example in incorrect_examples:
            labels = example.get("labels")
            if not isinstance(labels, list):
                continue
            for label in labels:
                if label in counts:
                    counts[str(label)] += 1

        num_incorrect = len(incorrect_examples)
        percents = {
            label: (count / num_incorrect) * 100 if num_incorrect else 0.0
            for label, count in counts.items()
        }
        plot_rows.append(
            PlotRow(
                name=graph,
                counts=counts,
                percents=percents,
                num_examples=len(examples_in_group),
                num_incorrect=num_incorrect,
                num_needs_review=sum(
                    1
                    for example in examples_in_group
                    if bool(example.get("needs_review"))
                ),
                graphs=(graph,),
                graph=graph,
                workflow=workflow,
                llm_model=llm_model,
                report_id=report_id,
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


def plot_title(title: str, llm_model: str) -> str:
    return f"Error type distribution: {model_title_name(llm_model)}"


def report_title(report: ReportPlotData) -> str:
    if len(report.rows) == 1:
        return report.rows[0].name.replace(chr(10), " / ")
    return report.report_id


def write_llm_comparison_pngs(
    *,
    rows: list[PlotRow],
    out_dir: Path,
    comparison_name: str,
    title: str,
) -> list[Path]:
    rows_by_llm: dict[str, list[PlotRow]] = defaultdict(list)
    for row in latest_rows_by_llm_workflow_graph(rows):
        rows_by_llm[row.llm_model or "unknown-model"].append(row)

    if not rows_by_llm:
        return []

    written: list[Path] = []
    multiple_llms = len(rows_by_llm) > 1
    for llm_model in sorted(rows_by_llm, key=natural_sort_key):
        llm_rows = disambiguate_duplicate_graph_rows(rows_by_llm[llm_model])
        output_path = comparison_output_path(
            out_dir=out_dir,
            comparison_name=comparison_name,
            llm_model=llm_model,
            include_llm=multiple_llms,
        )
        write_grouped_png(
            rows=llm_rows,
            output_path=output_path,
            title=plot_title(title, llm_model),
        )
        written.append(output_path)
    return written


def latest_rows_by_llm_workflow_graph(rows: list[PlotRow]) -> list[PlotRow]:
    latest: dict[tuple[str, str, str], PlotRow] = {}
    for row in rows:
        key = (row.llm_model, row.workflow, row.graph)
        current = latest.get(key)
        if current is None or report_sort_key(row.report_id) > report_sort_key(
            current.report_id
        ):
            latest[key] = row
    return list(latest.values())


def write_grouped_png(
    *,
    rows: list[PlotRow],
    output_path: Path,
    title: str,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    from matplotlib.patches import Patch

    layout = grouped_row_layout(rows)
    if not layout:
        return

    max_total = max((sum(row.counts.values()) for row, _ in layout), default=0)
    if max_total <= 0:
        max_total = 1

    fig_height = max(6.4, 1.8 + len(layout) * 0.50 + workflow_count(rows) * 0.68)
    fig, ax = plt.subplots(figsize=(14.5, fig_height), facecolor="white")
    ax.set_facecolor("white")

    bar_height = 0.58
    for row, y in layout:
        left = 0.0
        for label in ERROR_CATEGORIES:
            value = row.counts.get(label, 0.0)
            if value <= 0:
                continue
            ax.barh(
                y,
                value,
                left=left,
                height=bar_height,
                color=COLORS[label],
                edgecolor="white",
                linewidth=0.8,
            )
            label_x = left + value / 2
            narrow_segment = value < max(8, max_total * 0.045)
            ax.text(
                label_x,
                y,
                format_value(value, "count"),
                ha="center",
                va="center",
                color=contrast_color(COLORS[label]),
                fontsize=8 if narrow_segment else 10,
                fontweight="normal",
            )
            left += value
        if left == 0:
            ax.barh(
                y,
                max_total * 0.015,
                height=bar_height,
                color="#c7ccd1",
                edgecolor="white",
                linewidth=0.8,
            )

    y_ticks = [y for _, y in layout]
    y_labels = [graph_display_name(row.graph) for row, _ in layout]
    ax.set_yticks(y_ticks, y_labels, fontsize=11, fontweight="normal")
    ax.invert_yaxis()
    ax.set_xlim(0, max_total * 1.06)
    ax.set_xlabel("Number of errors", fontsize=12)
    ax.set_title(title, fontsize=17, fontweight="bold", loc="center", pad=18)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.grid(
        axis="x",
        color="#d7dce2",
        linewidth=0.8,
        alpha=0.9,
        linestyle=(0, (4, 4)),
    )
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#8c929b")
    ax.tick_params(axis="y", length=0, pad=10)
    ax.tick_params(axis="x", labelsize=10)

    for workflow, y in workflow_header_positions(rows):
        ax.text(
            0,
            y,
            workflow_display_name(workflow),
            ha="left",
            va="center",
            fontsize=13,
            fontweight="bold",
            linespacing=1.05,
            color="#15171a",
        )

    handles = [
        Patch(facecolor=COLORS[label], label=sentence_case_label(label))
        for label in ERROR_CATEGORIES
    ]
    legend = ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.075),
        ncol=3,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        fontsize=10,
    )
    legend.get_frame().set_edgecolor("#8c929b")
    legend.get_frame().set_linewidth(0.9)
    legend.get_frame().set_facecolor("#ffffff")

    fig.subplots_adjust(left=0.22, right=0.98, top=0.82, bottom=0.20)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path,
        format="png",
        dpi=180,
        facecolor="white",
        bbox_inches="tight",
    )
    plt.close(fig)


def grouped_row_layout(rows: list[PlotRow]) -> list[tuple[PlotRow, float]]:
    grouped_rows = group_rows_by_workflow(rows)
    layout: list[tuple[PlotRow, float]] = []
    y = 1.15
    for workflow in ordered_workflows(grouped_rows):
        y += 1.75
        for row in sorted(grouped_rows[workflow], key=lambda item: natural_sort_key(item.graph)):
            layout.append((row, y))
            y += 1.0
        y += 0.62
    return layout


def workflow_header_positions(rows: list[PlotRow]) -> list[tuple[str, float]]:
    grouped_rows = group_rows_by_workflow(rows)
    positions: list[tuple[str, float]] = []
    y = 1.15
    for workflow in ordered_workflows(grouped_rows):
        positions.append((workflow, y + 0.43))
        y += 1.75 + len(grouped_rows[workflow]) * 1.0 + 0.62
    return positions


def group_rows_by_workflow(rows: list[PlotRow]) -> dict[str, list[PlotRow]]:
    grouped_rows: dict[str, list[PlotRow]] = defaultdict(list)
    for row in rows:
        grouped_rows[row.workflow or "unknown-workflow"].append(row)
    return grouped_rows


def ordered_workflows(grouped_rows: dict[str, list[PlotRow]]) -> list[str]:
    preferred_order = {
        "single_llm": 0,
        "veri_cypher_no_entity_check": 1,
        "veri_cypher": 2,
    }
    return sorted(
        grouped_rows,
        key=lambda workflow: (
            preferred_order.get(workflow, len(preferred_order)),
            natural_sort_key(workflow),
        ),
    )


def workflow_count(rows: list[PlotRow]) -> int:
    return len({row.workflow for row in rows})


def workflow_display_name(workflow: str) -> str:
    names = {
        "single_llm": "Single LLM",
        "veri_cypher": "VeriCypher",
        "veri_cypher_no_entity_check": "VeriCypher (no entity check)",
    }
    return names.get(workflow, workflow.replace("_", " ").title())


def graph_display_name(graph: str) -> str:
    return graph.replace("_", " ")


def model_title_name(llm_model: str) -> str:
    model = display_model_name(llm_model)
    names = {
        "qwen/qwen3-coder-next": "Qwen 3 Coder Next",
        "qwen-qwen3-coder-next": "Qwen 3 Coder Next",
        "deepseek/deepseek-v4-flash": "Deepseek V4 Flash",
        "deepseek-deepseek-v4-flash": "Deepseek V4 Flash",
    }
    return names.get(model, model.replace("/", " ").replace("-", " ").title())


def write_grouped_svg(
    *,
    rows: list[PlotRow],
    output_path: Path,
    title: str,
    value_mode: str,
) -> None:
    width = 1440
    left_margin = 300
    right_margin = 36
    chart_width = width - left_margin - right_margin
    title_top = 30
    chart_top = 74
    bar_height = 30
    row_gap = 22
    header_height = 34
    group_gap = 24
    row_step = bar_height + row_gap

    grouped_rows: dict[str, list[PlotRow]] = defaultdict(list)
    for row in rows:
        grouped_rows[row.workflow or "unknown-workflow"].append(row)

    layout: list[tuple[PlotRow, int]] = []
    headers: list[tuple[str, int]] = []
    y = chart_top
    for workflow in sorted(grouped_rows, key=natural_sort_key):
        headers.append((workflow, y))
        y += header_height
        for row in sorted(
            grouped_rows[workflow],
            key=lambda item: (
                natural_sort_key(item.graph),
                natural_sort_key(item.report_id),
                natural_sort_key(item.name),
            ),
        ):
            layout.append((row, y))
            y += row_step
        y += group_gap

    legend_top = y + 10
    legend_height = 104
    height = legend_top + legend_height + 22

    values_by_row = [
        row.percents if value_mode == "percent" else row.counts for row, _ in layout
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
        ".title { font-size: 24px; font-weight: 750; }",
        ".group-header { font-size: 16px; font-weight: 750; }",
        ".legend { font-size: 14px; }",
        ".row-label { font-size: 14px; font-weight: 600; dominant-baseline: middle; }",
        ".bar-value { font-size: 14px; font-weight: 700; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        svg_text(32, title_top, title, class_name="title"),
    ]
    for workflow, header_y in headers:
        svg.append(
            svg_text(
                left_margin - 18,
                header_y + 21,
                workflow,
                class_name="group-header",
                anchor="end",
            )
        )
        svg.append(
            f'<line x1="{left_margin}" y1="{header_y + 18}" '
            f'x2="{width - right_margin}" y2="{header_y + 18}" '
            'stroke="#d0d5dc" stroke-width="1"/>'
        )

    svg.extend(
        draw_y_axis_for_layout(
            left_margin=left_margin,
            layout=layout,
            bar_height=bar_height,
        )
    )
    for row, row_y in layout:
        values = row.percents if value_mode == "percent" else row.counts
        svg.extend(
            draw_row(
                row=row,
                values=values,
                y=row_y,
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


def disambiguate_duplicate_graph_rows(rows: list[PlotRow]) -> list[PlotRow]:
    key_counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        key_counts[(row.workflow, row.graph)] += 1

    disambiguated: list[PlotRow] = []
    for row in rows:
        if key_counts[(row.workflow, row.graph)] <= 1:
            disambiguated.append(row)
            continue
        run_label = short_run_label(row.report_id)
        name = f"{row.graph}\n{run_label}" if run_label else row.graph
        disambiguated.append(replace(row, name=name))
    return disambiguated


def comparison_output_path(
    *,
    out_dir: Path,
    comparison_name: str,
    llm_model: str,
    include_llm: bool,
) -> Path:
    base_path = Path(comparison_name)
    if not include_llm:
        return (out_dir / base_path.name).with_suffix(".png")
    suffix = ".png"
    stem = base_path.stem if base_path.suffix else base_path.name
    return out_dir / f"{stem}_{safe_path_part(display_model_name(llm_model))}{suffix}"


def display_model_name(llm_model: str) -> str:
    return llm_model.split(":", maxsplit=1)[-1] if llm_model else "unknown-model"


def short_run_label(report_id: str) -> str:
    match = re.search(r"_(\d{8}_\d{6})$", report_id)
    return match.group(1) if match else report_id


def report_sort_key(report_id: str) -> tuple[str, str]:
    return (short_run_label(report_id), report_id)


def safe_path_part(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    cleaned = cleaned.strip("-._")
    return cleaned or "unknown"


def natural_sort_key(value: str) -> list[object]:
    parts = re.split(r"(\d+)", value.lower())
    return [int(part) if part.isdigit() else part for part in parts]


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


def draw_y_axis_for_layout(
    *,
    left_margin: int,
    layout: list[tuple[PlotRow, int]],
    bar_height: int,
) -> list[str]:
    if not layout:
        return []
    axis_top = layout[0][1] - 10
    axis_bottom = layout[-1][1] + bar_height + 10
    svg = [
        f'<line x1="{left_margin}" y1="{axis_top}" '
        f'x2="{left_margin}" y2="{axis_bottom}" '
        'stroke="#777d83" stroke-width="1.5"/>'
    ]
    for _, row_y in layout:
        center_y = row_y + bar_height / 2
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
