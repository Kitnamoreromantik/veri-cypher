"""Write a compact aggregate error-analysis plot for the IEEE paper."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = REPO_ROOT / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from error_analysis.plot_reports import COLORS  # noqa: E402
from error_analysis.plot_reports import contrast_color  # noqa: E402
from error_analysis.plot_reports import discover_report_paths  # noqa: E402
from error_analysis.plot_reports import latest_rows_by_llm_workflow_graph  # noqa: E402
from error_analysis.plot_reports import load_report  # noqa: E402
from error_analysis.plot_reports import model_title_name  # noqa: E402
from error_analysis.plot_reports import sentence_case_label  # noqa: E402
from error_analysis.plot_reports import workflow_display_name  # noqa: E402
from error_analysis.taxonomy import ERROR_CATEGORIES  # noqa: E402

WORKFLOW_ORDER = (
    "single_llm",
    "veri_cypher_no_entity_check",
    "veri_cypher",
)


def main() -> None:
    args = parse_args()
    report_paths = discover_report_paths([str(args.input)])
    if not report_paths:
        raise SystemExit(f"No error-analysis reports found under {args.input}")

    rows = [
        row
        for path in report_paths
        for row in load_report(path).graph_rows
    ]
    latest_rows = latest_rows_by_llm_workflow_graph(rows)
    aggregate_rows = aggregate_by_llm_workflow(latest_rows)
    write_plot(aggregate_rows, args.output)
    print(f"Wrote aggregate plot: {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw a compact aggregate error-analysis plot by LLM and workflow."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Directory containing error_analysis_*.json reports.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "experimental_results/CypherBench_parallel/error_analysis/"
            "composite_plots/error_analysis_aggregate_by_llm.png"
        ),
        help="Output PNG path.",
    )
    return parser.parse_args()


def aggregate_by_llm_workflow(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row.llm_model, row.workflow)].append(row)

    aggregate_rows = []
    for (llm_model, workflow), group in sorted(grouped.items()):
        counts = {label: 0.0 for label in ERROR_CATEGORIES}
        for row in group:
            for label in ERROR_CATEGORIES:
                counts[label] += row.counts.get(label, 0.0)
        first = group[0]
        aggregate_rows.append(
            replace(
                first,
                name=aggregate_workflow_label(workflow),
                counts=counts,
                graph="all",
                graphs=tuple(sorted({graph for row in group for graph in row.graphs})),
                num_examples=sum(row.num_examples for row in group),
                num_incorrect=sum(row.num_incorrect for row in group),
                num_needs_review=sum(row.num_needs_review for row in group),
            )
        )
    return aggregate_rows


def aggregate_workflow_label(workflow: str) -> str:
    if workflow == "veri_cypher_no_entity_check":
        return "VeriCypher\n(no entity check)"
    return workflow_display_name(workflow)


def write_plot(rows, output_path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows_by_llm = defaultdict(list)
    for row in rows:
        rows_by_llm[row.llm_model].append(row)

    llm_models = sorted(rows_by_llm, key=model_title_name)
    fig, axes = plt.subplots(
        1,
        len(llm_models),
        figsize=(9.2, 3.15),
        sharex=False,
        facecolor="white",
        constrained_layout=False,
    )
    if len(llm_models) == 1:
        axes = [axes]

    global_max = max(
        (sum(row.counts.values()) for row in rows),
        default=1,
    )
    if global_max <= 0:
        global_max = 1

    for ax, llm_model in zip(axes, llm_models):
        panel_rows = order_workflow_rows(rows_by_llm[llm_model])
        draw_panel(ax, llm_model, panel_rows, global_max)

    handles = [
        Patch(facecolor=COLORS[label], label=short_label(label))
        for label in ERROR_CATEGORIES
    ]
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=5,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        fontsize=7.0,
        columnspacing=1.0,
        handlelength=1.5,
    )
    legend.get_frame().set_edgecolor("#8c929b")
    legend.get_frame().set_linewidth(0.7)
    legend.get_frame().set_facecolor("#ffffff")

    fig.subplots_adjust(left=0.16, right=0.985, top=0.88, bottom=0.30, wspace=0.16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_panel(ax, llm_model: str, rows, global_max: float) -> None:
    ax.set_title(model_title_name(llm_model), fontsize=10, fontweight="normal", pad=6)
    ax.set_facecolor("white")

    y_positions = list(range(len(rows)))
    for y, row in zip(y_positions, rows):
        left = 0.0
        total = sum(row.counts.values())
        for label in ERROR_CATEGORIES:
            value = row.counts.get(label, 0.0)
            if value <= 0:
                continue
            ax.barh(
                y,
                value,
                left=left,
                height=0.42,
                color=COLORS[label],
                edgecolor="white",
                linewidth=0.5,
            )
            if value >= max(8, global_max * 0.04):
                ax.text(
                    left + value / 2,
                    y,
                    str(int(value)),
                    ha="center",
                    va="center",
                    fontsize=6.7,
                    color=contrast_color(COLORS[label]),
                )
            left += value
        ax.text(
            total + global_max * 0.012,
            y,
            str(int(total)),
            ha="left",
            va="center",
            fontsize=7.0,
            color="#1f2937",
        )

    ax.set_yticks(y_positions, [row.name for row in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, global_max * 1.12)
    ax.grid(axis="x", color="#d7dce2", linewidth=0.6, linestyle=(0, (3, 3)))
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=7)
    ax.tick_params(axis="y", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#8c929b")
    ax.set_xlabel("Error labels", fontsize=8)


def order_workflow_rows(rows):
    by_workflow = {row.workflow: row for row in rows}
    ordered = [by_workflow[workflow] for workflow in WORKFLOW_ORDER if workflow in by_workflow]
    ordered.extend(
        row for row in sorted(rows, key=lambda item: item.workflow) if row.workflow not in WORKFLOW_ORDER
    )
    return ordered


def short_label(label: str) -> str:
    names = {
        "Syntax Error": "Syntax",
        "Wrong Ent/Rel/Property type": "Wrong type",
        "Reversed Direction": "Reversed dir.",
        "Entity Linking": "Entity link",
        "Schema Violation": "Schema",
        "Pattern Not Aligned with Question": "Pattern",
        "Incorrect Grouping": "Grouping",
        "Incorrect Filtering": "Filtering",
        "Results Not Aligned with Question": "Result alignment",
        "Incorrect Deduplication": "Deduplication",
    }
    return names.get(label, sentence_case_label(label))


if __name__ == "__main__":
    main()
