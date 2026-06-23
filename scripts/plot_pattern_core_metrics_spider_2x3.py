"""Write a 2x3 combined spider plot for selected LLM pattern metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = REPO_ROOT / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from metrics.metrics_by_template_and_patterns.run import chart_from_json  # noqa: E402
from metrics.metrics_by_template_and_patterns.run import plot_radar_axes  # noqa: E402


LLM_ORDER = ("deepseek-v4-flash", "qwen3-coder-next")
METRIC_ORDER = (
    "answer_set_f1_norm",
    "provenance_subgraph_jaccard_similarity",
    "executable",
)
DEFAULT_CHART_ID = "special_match_patterns"


def main() -> None:
    args = parse_args()
    axis_label_map = load_json(args.input / "llm" / LLM_ORDER[0] / "axis_label_map.json")
    method_label_map = load_json(args.input / "llm" / LLM_ORDER[0] / "method_label_map.json")
    charts = {
        (llm, metric): load_chart(args.input, llm, metric, args.chart_id)
        for llm in LLM_ORDER
        for metric in METRIC_ORDER
    }
    write_plot(charts, axis_label_map, method_label_map, args.output, args.chart_id)
    print(f"Wrote combined spider plot: {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine selected per-LLM MATCH-pattern spider plots into a 2x3 PNG."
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
            "metrics_by_template_and_patterns/llm/pattern_core_metrics_special_spider_2x3.png"
        ),
        help="Output PNG path.",
    )
    parser.add_argument(
        "--chart-id",
        choices=("basic_match_patterns", "special_match_patterns"),
        default=DEFAULT_CHART_ID,
        help=f"Pattern chart group to combine. Default: {DEFAULT_CHART_ID}.",
    )
    return parser.parse_args()


def load_chart(root: Path, llm: str, metric: str, chart_id: str):
    path = root / "llm" / llm / metric / f"{metric}_{chart_id}.json"
    return chart_from_json(load_json(path))


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_plot(
    charts: dict,
    axis_label_map: dict,
    method_label_map: dict,
    output_path: Path,
    chart_id: str,
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13.0, 8.4),
        subplot_kw={"polar": True},
        facecolor="white",
    )

    handles = []
    labels = []
    for row_index, llm in enumerate(LLM_ORDER):
        for col_index, metric in enumerate(METRIC_ORDER):
            ax = axes[row_index, col_index]
            current_handles, current_labels = plot_radar_axes(
                ax,
                chart=charts[(llm, metric)],
                axis_label_map=axis_label_map,
                method_label_map=method_label_map,
                compact=True,
            )
            if not handles:
                handles = current_handles
                labels = current_labels

    add_row_labels(fig, axes)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
        frameon=True,
        fancybox=False,
        edgecolor="#777777",
        facecolor="white",
        fontsize=12,
        prop={"weight": "normal", "size": 12},
    )
    fig.subplots_adjust(left=0.055, right=0.98, top=0.86, bottom=0.13, wspace=-0.10, hspace=0.88)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def add_row_labels(fig, axes) -> None:
    for row_index, llm in enumerate(LLM_ORDER):
        row_axes = axes[row_index, :]
        positions = [ax.get_position() for ax in row_axes]
        top = max(position.y1 for position in positions)
        bottom = min(position.y0 for position in positions)
        fig.text(
            0.025,
            (top + bottom) / 2,
            model_label(llm),
            rotation=90,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="normal",
        )


def model_label(llm: str) -> str:
    return {
        "deepseek-v4-flash": "DeepSeek V4 Flash",
        "qwen3-coder-next": "Qwen3 Coder Next",
    }[llm]


if __name__ == "__main__":
    main()
