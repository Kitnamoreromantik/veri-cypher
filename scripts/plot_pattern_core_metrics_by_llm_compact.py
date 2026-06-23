"""Write a compact combined pattern-metric plot for both LLM backbones."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


LLM_ORDER = ("deepseek-v4-flash", "qwen3-coder-next")
METRIC_ORDER = (
    "answer_set_f1_norm",
    "provenance_subgraph_jaccard_similarity",
    "executable",
)
PATTERN_GROUPS = (
    ("basic_match_patterns", "Basic MATCH"),
    ("special_match_patterns", "Special MATCH"),
)
WORKFLOW_ORDER = ("single_llm", "veri_cypher_no_entity_check", "veri_cypher")
WORKFLOW_COLORS = {
    "single_llm": "#4E79A7",
    "veri_cypher_no_entity_check": "#B07AA1",
    "veri_cypher": "#D65F5F",
}
WORKFLOW_MARKERS = {
    "single_llm": "o",
    "veri_cypher_no_entity_check": "s",
    "veri_cypher": "^",
}


def main() -> None:
    args = parse_args()
    charts = load_charts(args.input)
    write_plot(charts, args.output)
    print(f"Wrote compact pattern plot: {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine per-LLM pattern core metric JSON files into one compact PNG."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="metrics_by_template_and_patterns directory containing llm/* JSON outputs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "experimental_results/CypherBench_parallel/metric_plots/"
            "metrics_by_template_and_patterns/llm/pattern_core_metrics_by_llm_compact.png"
        ),
        help="Output PNG path.",
    )
    return parser.parse_args()


def load_charts(root: Path) -> dict[tuple[str, str, str], dict]:
    charts: dict[tuple[str, str, str], dict] = {}
    for llm in LLM_ORDER:
        llm_root = root / "llm" / llm
        for metric in METRIC_ORDER:
            for chart_id, _group_label in PATTERN_GROUPS:
                path = llm_root / metric / f"{metric}_{chart_id}.json"
                with path.open("r", encoding="utf-8") as fh:
                    charts[(llm, metric, chart_id)] = json.load(fh)
    return charts


def write_plot(charts: dict[tuple[str, str, str], dict], output_path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    labels, group_spans = pattern_labels(charts)
    y_positions = list(range(len(labels)))

    fig, axes = plt.subplots(
        len(LLM_ORDER),
        len(METRIC_ORDER),
        figsize=(9.1, 5.4),
        sharex=True,
        sharey=True,
        facecolor="white",
    )

    for row_index, llm in enumerate(LLM_ORDER):
        for col_index, metric in enumerate(METRIC_ORDER):
            ax = axes[row_index, col_index]
            draw_panel(ax, charts, llm, metric, y_positions, labels, group_spans)
            if row_index == 0:
                ax.set_title(metric_label(metric), fontsize=9.5, fontweight="normal", pad=6)
            if col_index == 0:
                ax.set_ylabel(model_label(llm), fontsize=9.5, fontweight="normal")

    for ax in axes[:, 0]:
        ax.set_yticks(y_positions, labels, fontsize=7.0)
    for ax in axes[:, 1:].flat:
        ax.tick_params(axis="y", labelleft=False)

    handles = [
        Line2D(
            [0],
            [0],
            color=WORKFLOW_COLORS[workflow],
            marker=WORKFLOW_MARKERS[workflow],
            linewidth=1.2,
            markersize=4.8,
            label=workflow_label(workflow),
        )
        for workflow in WORKFLOW_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=3,
        frameon=True,
        fancybox=False,
        edgecolor="#8c929b",
        facecolor="white",
        fontsize=8,
        handlelength=1.8,
        columnspacing=1.4,
    )

    fig.subplots_adjust(left=0.18, right=0.99, top=0.93, bottom=0.15, wspace=0.12, hspace=0.20)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_panel(
    ax,
    charts: dict[tuple[str, str, str], dict],
    llm: str,
    metric: str,
    y_positions: list[int],
    labels: list[str],
    group_spans: list[tuple[str, int, int]],
) -> None:
    ax.set_facecolor("white")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.55, len(labels) - 0.45)
    ax.invert_yaxis()
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", ".25", ".5", ".75", "1"], fontsize=7)
    ax.grid(axis="x", color="#d7dce2", linewidth=0.6, linestyle=(0, (3, 3)))
    ax.grid(axis="y", color="#eef1f4", linewidth=0.45)
    ax.set_axisbelow(True)

    values_by_workflow = {workflow: [] for workflow in WORKFLOW_ORDER}
    for chart_id, _group_label in PATTERN_GROUPS:
        chart = charts[(llm, metric, chart_id)]
        for workflow in WORKFLOW_ORDER:
            values_by_workflow[workflow].extend(chart["values"][workflow])

    offsets = {"single_llm": -0.18, "veri_cypher_no_entity_check": 0.0, "veri_cypher": 0.18}
    for workflow in WORKFLOW_ORDER:
        ys = [position + offsets[workflow] for position in y_positions]
        ax.plot(
            values_by_workflow[workflow],
            ys,
            color=WORKFLOW_COLORS[workflow],
            marker=WORKFLOW_MARKERS[workflow],
            linewidth=1.1,
            markersize=3.7,
            alpha=0.95,
        )

    for _label, start, _end in group_spans:
        if start > 0:
            ax.axhline(start - 0.5, color="#8c929b", linewidth=0.75)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8c929b")
    ax.spines["bottom"].set_color("#8c929b")
    ax.tick_params(axis="y", length=0)


def pattern_labels(charts: dict[tuple[str, str, str], dict]) -> tuple[list[str], list[tuple[str, int, int]]]:
    labels: list[str] = []
    group_spans: list[tuple[str, int, int]] = []
    start = 0
    for chart_id, group_label in PATTERN_GROUPS:
        chart = charts[(LLM_ORDER[0], METRIC_ORDER[0], chart_id)]
        group_labels = [display_axis_label(axis) for axis in chart["axes"]]
        labels.extend(group_labels)
        end = start + len(group_labels) - 1
        group_spans.append((group_label, start, end))
        start = end + 1
    return labels, group_spans


def display_axis_label(axis: str) -> str:
    labels = {
        "basic_(n)": "(n)",
        "basic_(n)-(m0)": "(n)-(m0)",
        "basic_(n)-(m0)-(m1*)": "(n)-(m0)-(m1*)",
        "basic_(n)-(m0*)": "(n)-(m0*)",
        "basic_(n)-(m0*),(n)-(m1*)": "(n)-(m0*) / (n)-(m1*)",
        "basic_(n)=(m0)": "(n)=(m0)",
        "basic_(n*)": "(n*)",
        "special_comparison": "Comparison",
        "special_optional-match": "Optional Match",
        "special_three-node-groupby": "Group By",
        "special_time-sensitive": "Time-sensitive",
        "special_union": "Union",
    }
    return labels.get(axis, axis)


def metric_label(metric: str) -> str:
    return {
        "answer_set_f1_norm": "Mean Norm. Answer Set F1",
        "provenance_subgraph_jaccard_similarity": "Mean PSJS",
        "executable": "Executables",
    }[metric]


def model_label(llm: str) -> str:
    return {
        "deepseek-v4-flash": "DeepSeek V4 Flash",
        "qwen3-coder-next": "Qwen3 Coder Next",
    }[llm]


def workflow_label(workflow: str) -> str:
    return {
        "single_llm": "Single LLM",
        "veri_cypher_no_entity_check": "VeriCypher\n(no entity check)",
        "veri_cypher": "VeriCypher",
    }[workflow]


if __name__ == "__main__":
    main()
