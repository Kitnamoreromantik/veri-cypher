"""Generate publication-friendly LaTeX tables from saved metric outputs.

Examples:
  uv run python app/metrics/latex_table/run.py \
    --results-root experimental_results/CypherBench_parallel

  uv run python app/metrics/latex_table/run.py \
    --results-root experimental_results/CypherBench_parallel \
    --table-type usage
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from dataclasses import field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = REPO_ROOT / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from experiment_config import DEFAULT_CONFIG_PATH, load_experiment_config  # noqa: E402

KNOWN_METRIC_SUFFIXES = (
    "_answer_denotation",
    "_answer_set_f1",
    "_executable",
    "_execution_accuracy",
    "_provenance_subgraph_jaccard_similarity",
    "_llm_answer_judge",
)

DEFAULT_CAPTION = "CypherBench metric summary. Values are percentages."
DEFAULT_LABEL = "table:workflow_metric_comparison"
DEFAULT_OUTPUT_STEM = "metrics_table"
DEFAULT_USAGE_CAPTION = (
    "CypherBench LLM usage summary. Values are totals over result rows."
)
DEFAULT_USAGE_LABEL = "table:workflow_llm_usage_comparison"
DEFAULT_USAGE_OUTPUT_STEM = "llm_usage_table"
LATEX_AUX_SUFFIXES = (".aux", ".fdb_latexmk", ".fls", ".log")
MISSING_VALUE = "--"
WORKFLOW_LABELS = {
    "single_llm": "Single",
    "veri_cypher": "VeriCypher",
    "veri_cypher_no_entity_check": "VeriCypher\n(no entity check)",
    "baseline_1": "Baseline 1",
    "baseline_2": "Baseline 2",
    "proposed": "Proposed",
}
WORKFLOW_ORDER = (
    "baseline_1",
    "baseline_2",
    "single_llm",
    "veri_cypher_no_entity_check",
    "veri_cypher",
    "proposed",
)


@dataclass(frozen=True)
class MetricSpec:
    source_metric: str
    metric_id: str
    mean_field: str
    title: str


@dataclass(frozen=True)
class UsageSpec:
    usage_id: str
    title: str


@dataclass
class ExperimentSummary:
    experiment_result_id: str
    dataset: str
    graph: str
    workflow: str
    llm_model: str
    num_examples: int
    values: dict[str, float] = field(default_factory=dict)
    result_path: str = ""
    source_files: set[str] = field(default_factory=set)


@dataclass
class ValueAccumulator:
    weighted_total: float = 0.0
    weight: int = 0

    def add(self, value: float, weight: int) -> None:
        self.weighted_total += value * weight
        self.weight += weight

    @property
    def mean(self) -> float | None:
        if self.weight <= 0:
            return None
        return self.weighted_total / self.weight


@dataclass
class TableRow:
    dataset: str
    series: str
    run_label: str
    run_count: int
    num_examples: int
    values: dict[str, float | None]
    source_files: tuple[str, ...]


METRIC_SPECS = (
    MetricSpec(
        source_metric="executable",
        metric_id="executable",
        mean_field="mean_executable",
        title="EX",
    ),
    MetricSpec(
        source_metric="execution_accuracy",
        metric_id="execution_accuracy",
        mean_field="mean_execution_accuracy",
        title="EA",
    ),
    MetricSpec(
        source_metric="provenance_subgraph_jaccard_similarity",
        metric_id="provenance_subgraph_jaccard_similarity",
        mean_field="mean_provenance_subgraph_jaccard_similarity",
        title="PSJS",
    ),
    MetricSpec(
        source_metric="answer_denotation",
        metric_id="answer_exact_match_norm",
        mean_field="mean_answer_exact_match_norm",
        title="AEM",
    ),
    MetricSpec(
        source_metric="answer_denotation",
        metric_id="answer_cell_f1_norm",
        mean_field="mean_answer_cell_f1_norm",
        title="Cell F1",
    ),
    MetricSpec(
        source_metric="answer_denotation",
        metric_id="answer_row_f1_norm",
        mean_field="mean_answer_row_f1_norm",
        title="Row F1",
    ),
    MetricSpec(
        source_metric="answer_set_f1",
        metric_id="answer_set_f1_norm",
        mean_field="mean_answer_set_f1_norm",
        title="Set F1",
    ),
    MetricSpec(
        source_metric="llm_answer_judge",
        metric_id="llm_answer_judge",
        mean_field="mean_llm_judge_score",
        title="LLM Judge",
    ),
)

USAGE_SPECS = (
    UsageSpec(usage_id="llm_calls", title="Calls"),
    UsageSpec(usage_id="prompt_tokens", title="Prompt Tok."),
    UsageSpec(usage_id="completion_tokens", title="Compl. Tok."),
    UsageSpec(usage_id="total_tokens", title="Total Tok."),
)


def main() -> None:
    args = parse_args()
    results_root = resolve_results_root(args.results_root, args.config)

    output_dir = resolve_output_dir(args.out_dir, results_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.table_type == "usage":
        tex = usage_table_document(results_root, args)
    else:
        tex = metric_table_document(results_root, args)

    output_stem = args.output_stem or (
        DEFAULT_USAGE_OUTPUT_STEM if args.table_type == "usage" else DEFAULT_OUTPUT_STEM
    )
    tex_path = output_dir / f"{output_stem}.tex"
    tex_path.write_text(tex, encoding="utf-8")

    pdf_path = tex_path.with_suffix(".pdf")
    if args.compile_pdf:
        pdf_path = compile_pdf(tex_path)

    cleanup_output_dir(
        output_dir,
        keep_paths=latex_output_keep_paths(output_dir, tex_path, pdf_path),
    )

    print(f"Wrote: {tex_path}")
    if args.compile_pdf:
        print(f"Wrote: {pdf_path}")


def metric_table_document(results_root: Path, args: argparse.Namespace) -> str:
    metric_paths = discover_metric_paths(results_root)
    if not metric_paths:
        raise SystemExit(f"No metric JSON files found under {results_root}")

    summaries = load_experiment_summaries(metric_paths)
    if not summaries:
        raise SystemExit(
            f"No experiment-level metric summaries found under {results_root}"
        )

    metric_specs = selected_metric_specs(set(args.metric or ()))
    if not metric_specs:
        raise SystemExit("No metric columns matched the selected metrics.")

    table_data = build_metric_matrix(summaries, metric_specs=metric_specs)
    metric_specs = metric_specs_with_matrix_values(table_data, metric_specs)
    if (
        not metric_specs
        or not table_data.datasets
        or not table_data.llms
        or not table_data.workflows
    ):
        raise SystemExit("No table cells matched the discovered metric summaries.")

    return render_standalone_latex_document(
        render_workflow_metric_table(
            table_data,
            metric_specs=metric_specs,
            caption=args.caption or DEFAULT_CAPTION,
            label=args.label or DEFAULT_LABEL,
            score_scale=args.score_scale,
        )
    )


def usage_table_document(results_root: Path, args: argparse.Namespace) -> str:
    metric_paths = discover_metric_paths(results_root)
    summaries = load_experiment_summaries(metric_paths) if metric_paths else []
    usage_summaries = load_usage_summaries(results_root, summaries=summaries)
    if not usage_summaries:
        raise SystemExit(f"No result rows with llm_usage found under {results_root}")

    usage_specs = selected_usage_specs(set(args.usage_metric or ()))
    if not usage_specs:
        raise SystemExit("No usage columns matched the selected usage metrics.")

    table_data = build_usage_matrix(usage_summaries, usage_specs=usage_specs)
    usage_specs = usage_specs_with_matrix_values(table_data, usage_specs)
    if (
        not usage_specs
        or not table_data.datasets
        or not table_data.llms
        or not table_data.workflows
    ):
        raise SystemExit("No table cells matched the discovered LLM usage.")

    return render_standalone_latex_document(
        render_workflow_usage_table(
            table_data,
            usage_specs=usage_specs,
            caption=args.caption or DEFAULT_USAGE_CAPTION,
            label=args.label or DEFAULT_USAGE_LABEL,
        )
    )


@dataclass(frozen=True)
class MetricMatrix:
    datasets: tuple[str, ...]
    llms: tuple[str, ...]
    workflows: tuple[str, ...]
    values: dict[tuple[str, str, str, str], float | None]
    averages: dict[tuple[str, str, str], float | None]


@dataclass
class UsageSummary:
    experiment_result_id: str
    dataset: str
    graph: str
    workflow: str
    llm_model: str
    num_examples: int
    values: dict[str, float]
    source_file: str


def build_metric_matrix(
    summaries: list[ExperimentSummary],
    *,
    metric_specs: tuple[MetricSpec, ...],
) -> MetricMatrix:
    value_accumulators: dict[tuple[str, str, str, str], ValueAccumulator] = defaultdict(
        ValueAccumulator
    )
    average_accumulators: dict[tuple[str, str, str], ValueAccumulator] = defaultdict(
        ValueAccumulator
    )
    datasets = set()
    llms = set()
    workflows = set()

    for summary in summaries:
        metric_values: list[tuple[MetricSpec, float]] = []
        for spec in metric_specs:
            value = summary.values.get(spec.metric_id)
            if value is not None:
                metric_values.append((spec, value))
        if not metric_values:
            continue

        dataset = summary.dataset or summary.graph or "unknown"
        llm = summary.llm_model or "unknown"
        workflow = summary.workflow or "unknown"
        weight = max(summary.num_examples, 1)
        datasets.add(dataset)
        llms.add(llm)
        workflows.add(workflow)

        for spec, value in metric_values:
            value_accumulators[(dataset, spec.metric_id, llm, workflow)].add(
                value,
                weight,
            )
            average_accumulators[(spec.metric_id, llm, workflow)].add(value, weight)

    sorted_datasets = tuple(sorted(datasets, key=natural_sort_key))
    sorted_llms = tuple(
        sorted(llms, key=lambda value: natural_sort_key(llm_label(value)))
    )
    sorted_workflows = tuple(sorted(workflows, key=workflow_sort_key))

    return MetricMatrix(
        datasets=sorted_datasets,
        llms=sorted_llms,
        workflows=sorted_workflows,
        values={
            key: accumulator.mean for key, accumulator in value_accumulators.items()
        },
        averages={
            key: accumulator.mean for key, accumulator in average_accumulators.items()
        },
    )


def build_usage_matrix(
    summaries: list[UsageSummary],
    *,
    usage_specs: tuple[UsageSpec, ...],
) -> MetricMatrix:
    values: dict[tuple[str, str, str, str], float] = defaultdict(float)
    totals: dict[tuple[str, str, str], float] = defaultdict(float)
    datasets = set()
    llms = set()
    workflows = set()

    for summary in summaries:
        dataset = summary.dataset or summary.graph or "unknown"
        llm = summary.llm_model or "unknown"
        workflow = summary.workflow or "unknown"
        datasets.add(dataset)
        llms.add(llm)
        workflows.add(workflow)

        for spec in usage_specs:
            value = summary.values.get(spec.usage_id)
            if value is None:
                continue
            values[(dataset, spec.usage_id, llm, workflow)] += value
            totals[(spec.usage_id, llm, workflow)] += value

    sorted_datasets = tuple(sorted(datasets, key=natural_sort_key))
    sorted_llms = tuple(
        sorted(llms, key=lambda value: natural_sort_key(llm_label(value)))
    )
    sorted_workflows = tuple(sorted(workflows, key=workflow_sort_key))

    return MetricMatrix(
        datasets=sorted_datasets,
        llms=sorted_llms,
        workflows=sorted_workflows,
        values=dict(values),
        averages=dict(totals),
    )


def render_workflow_metric_table(
    table_data: MetricMatrix,
    *,
    metric_specs: tuple[MetricSpec, ...],
    caption: str,
    label: str,
    score_scale: str,
) -> str:
    metric_specs = metric_specs_with_matrix_values(table_data, metric_specs)
    workflow_count = len(table_data.workflows)
    column_spec = (
        "@{}ll|" + "|".join("c" * workflow_count for _ in table_data.llms) + "@{}"
    )
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\renewcommand{\\arraystretch}{1.2}",
        "",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{column_spec}}}",
        latex_matrix_header(table_data),
        "\\hline",
    ]

    for dataset in table_data.datasets:
        dataset_block = latex_dataset_block(
            dataset,
            table_data,
            metric_specs=metric_specs,
            score_scale=score_scale,
        )
        if not dataset_block:
            continue
        lines.extend(dataset_block)
        lines.append("\\hline")

    lines.extend(
        latex_average_block(
            table_data,
            metric_specs=metric_specs,
            score_scale=score_scale,
        )
    )
    lines.extend(
        [
            "\\end{tabular}%",
            "}",
            "",
            f"\\caption{{{escape_latex(caption)}}}",
            f"\\label{{{label}}}",
            "\\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def render_workflow_usage_table(
    table_data: MetricMatrix,
    *,
    usage_specs: tuple[UsageSpec, ...],
    caption: str,
    label: str,
) -> str:
    usage_specs = usage_specs_with_matrix_values(table_data, usage_specs)
    workflow_count = len(table_data.workflows)
    column_spec = (
        "@{}ll|" + "|".join("c" * workflow_count for _ in table_data.llms) + "@{}"
    )
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\renewcommand{\\arraystretch}{1.2}",
        "",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{column_spec}}}",
        latex_matrix_header_with_value_title(table_data, value_title="Usage"),
        "\\hline",
    ]

    for dataset in table_data.datasets:
        dataset_block = latex_usage_dataset_block(
            dataset,
            table_data,
            usage_specs=usage_specs,
        )
        if not dataset_block:
            continue
        lines.extend(dataset_block)
        lines.append("\\hline")

    lines.extend(latex_usage_total_block(table_data, usage_specs=usage_specs))
    lines.extend(
        [
            "\\end{tabular}%",
            "}",
            "",
            f"\\caption{{{escape_latex(caption)}}}",
            f"\\label{{{label}}}",
            "\\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def latex_matrix_header(table_data: MetricMatrix) -> str:
    return latex_matrix_header_with_value_title(table_data, value_title="Metric")


def latex_matrix_header_with_value_title(
    table_data: MetricMatrix,
    *,
    value_title: str,
) -> str:
    workflow_header_rule = latex_workflow_header_rule(table_data)
    first_header = [
        "",
        "",
    ]
    for index, llm in enumerate(table_data.llms):
        alignment = "c|" if index < len(table_data.llms) - 1 else "c"
        first_header.append(
            f"\\multicolumn{{{len(table_data.workflows)}}}{{{alignment}}}"
            f"{{\\textbf{{{escape_latex(llm_label(llm))}}}}}"
        )

    second_header = [
        latex_workflow_header_cell(workflow)
        for _llm in table_data.llms
        for workflow in table_data.workflows
    ]

    return "\n".join(
        [
            " & ".join(first_header) + " \\\\",
            workflow_header_rule,
            f"\\textbf{{Graph}} & \\textbf{{{escape_latex(value_title)}}} & "
            + " & ".join(second_header)
            + " \\\\",
        ]
    )


def latex_workflow_header_rule(table_data: MetricMatrix) -> str:
    workflow_rules = ["-" * len(table_data.workflows) for _llm in table_data.llms]
    return "\\hhline{~~|" + "|".join(workflow_rules) + "}"


def latex_workflow_header_cell(workflow: str) -> str:
    label_lines = [
        line.strip() for line in workflow_label(workflow).splitlines() if line.strip()
    ]
    header_strut = "\\rule{0pt}{2.8ex}"
    if len(label_lines) <= 1:
        return (
            header_strut
            + f"\\textbf{{{escape_latex(label_lines[0] if label_lines else workflow)}}}"
        )
    return (
        "\\shortstack{"
        + r"\\".join(
            (
                f"{header_strut}\\textbf{{{escape_latex(line)}}}"
                if index == 0
                else f"\\textbf{{{escape_latex(line)}}}"
            )
            for index, line in enumerate(label_lines)
        )
        + "}"
    )


def latex_dataset_block(
    dataset: str,
    table_data: MetricMatrix,
    *,
    metric_specs: tuple[MetricSpec, ...],
    score_scale: str,
) -> list[str]:
    metric_specs = metric_specs_with_dataset_values(table_data, dataset, metric_specs)
    lines = []
    for index, spec in enumerate(metric_specs):
        dataset_cell = (
            f"\\multirow{{{len(metric_specs)}}}{{*}}"
            f"{{{latex_dataset_label_cell(dataset)}}}"
            if index == 0
            else ""
        )
        values = [
            format_matrix_value(
                table_data.values.get((dataset, spec.metric_id, llm, workflow)),
                score_scale=score_scale,
            )
            for llm in table_data.llms
            for workflow in table_data.workflows
        ]
        lines.append(
            " & ".join(
                [
                    dataset_cell,
                    escape_latex(spec.title),
                    *values,
                ]
            )
            + " \\\\"
        )
    return lines


def latex_average_block(
    table_data: MetricMatrix,
    *,
    metric_specs: tuple[MetricSpec, ...],
    score_scale: str,
) -> list[str]:
    metric_specs = metric_specs_with_average_values(table_data, metric_specs)
    lines = []
    for index, spec in enumerate(metric_specs):
        dataset_cell = (
            f"\\multirow{{{len(metric_specs)}}}{{*}}{{\\textbf{{Average}}}}"
            if index == 0
            else ""
        )
        values = [
            format_matrix_value(
                table_data.averages.get((spec.metric_id, llm, workflow)),
                score_scale=score_scale,
                bold=is_best_average_value(table_data, spec.metric_id, llm, workflow),
            )
            for llm in table_data.llms
            for workflow in table_data.workflows
        ]
        lines.append(
            " & ".join(
                [
                    dataset_cell,
                    escape_latex(spec.title),
                    *values,
                ]
            )
            + " \\\\"
        )
    return lines


def latex_usage_dataset_block(
    dataset: str,
    table_data: MetricMatrix,
    *,
    usage_specs: tuple[UsageSpec, ...],
) -> list[str]:
    usage_specs = usage_specs_with_dataset_values(table_data, dataset, usage_specs)
    lines = []
    for index, spec in enumerate(usage_specs):
        dataset_cell = (
            f"\\multirow{{{len(usage_specs)}}}{{*}}"
            f"{{{latex_dataset_label_cell(dataset)}}}"
            if index == 0
            else ""
        )
        values = [
            format_usage_value(
                table_data.values.get((dataset, spec.usage_id, llm, workflow))
            )
            for llm in table_data.llms
            for workflow in table_data.workflows
        ]
        lines.append(
            " & ".join(
                [
                    dataset_cell,
                    escape_latex(spec.title),
                    *values,
                ]
            )
            + " \\\\"
        )
    return lines


def latex_usage_total_block(
    table_data: MetricMatrix,
    *,
    usage_specs: tuple[UsageSpec, ...],
) -> list[str]:
    usage_specs = usage_specs_with_total_values(table_data, usage_specs)
    lines = []
    for index, spec in enumerate(usage_specs):
        dataset_cell = (
            f"\\multirow{{{len(usage_specs)}}}{{*}}{{\\textbf{{Total}}}}"
            if index == 0
            else ""
        )
        values = [
            format_usage_value(table_data.averages.get((spec.usage_id, llm, workflow)))
            for llm in table_data.llms
            for workflow in table_data.workflows
        ]
        lines.append(
            " & ".join(
                [
                    dataset_cell,
                    escape_latex(spec.title),
                    *values,
                ]
            )
            + " \\\\"
        )
    return lines


def is_best_average_value(
    table_data: MetricMatrix,
    metric_id: str,
    llm: str,
    workflow: str,
) -> bool:
    value = table_data.averages.get((metric_id, llm, workflow))
    if value is None:
        return False
    candidates = [
        table_data.averages.get((metric_id, llm, candidate_workflow))
        for candidate_workflow in table_data.workflows
    ]
    best = max(
        (candidate for candidate in candidates if candidate is not None), default=None
    )
    return best is not None and abs(value - best) < 1e-12


def metric_specs_with_matrix_values(
    table_data: MetricMatrix,
    metric_specs: tuple[MetricSpec, ...],
) -> tuple[MetricSpec, ...]:
    metric_ids = {
        metric_id
        for (_dataset, metric_id, _llm, _workflow), value in table_data.values.items()
        if value is not None
    }
    return tuple(spec for spec in metric_specs if spec.metric_id in metric_ids)


def metric_specs_with_dataset_values(
    table_data: MetricMatrix,
    dataset: str,
    metric_specs: tuple[MetricSpec, ...],
) -> tuple[MetricSpec, ...]:
    return tuple(
        spec
        for spec in metric_specs
        if any(
            table_data.values.get((dataset, spec.metric_id, llm, workflow)) is not None
            for llm in table_data.llms
            for workflow in table_data.workflows
        )
    )


def metric_specs_with_average_values(
    table_data: MetricMatrix,
    metric_specs: tuple[MetricSpec, ...],
) -> tuple[MetricSpec, ...]:
    return tuple(
        spec
        for spec in metric_specs
        if any(
            table_data.averages.get((spec.metric_id, llm, workflow)) is not None
            for llm in table_data.llms
            for workflow in table_data.workflows
        )
    )


def usage_specs_with_matrix_values(
    table_data: MetricMatrix,
    usage_specs: tuple[UsageSpec, ...],
) -> tuple[UsageSpec, ...]:
    usage_ids = {
        usage_id
        for (_dataset, usage_id, _llm, _workflow), value in table_data.values.items()
        if value is not None
    }
    return tuple(spec for spec in usage_specs if spec.usage_id in usage_ids)


def usage_specs_with_dataset_values(
    table_data: MetricMatrix,
    dataset: str,
    usage_specs: tuple[UsageSpec, ...],
) -> tuple[UsageSpec, ...]:
    return tuple(
        spec
        for spec in usage_specs
        if any(
            table_data.values.get((dataset, spec.usage_id, llm, workflow)) is not None
            for llm in table_data.llms
            for workflow in table_data.workflows
        )
    )


def usage_specs_with_total_values(
    table_data: MetricMatrix,
    usage_specs: tuple[UsageSpec, ...],
) -> tuple[UsageSpec, ...]:
    return tuple(
        spec
        for spec in usage_specs
        if any(
            table_data.averages.get((spec.usage_id, llm, workflow)) is not None
            for llm in table_data.llms
            for workflow in table_data.workflows
        )
    )


def format_matrix_value(
    value: float | None,
    *,
    score_scale: str,
    bold: bool = False,
) -> str:
    if value is None:
        formatted = MISSING_VALUE
    elif score_scale == "fraction":
        formatted = f"{value:.3f}"
    else:
        formatted = f"{value * 100:.2f}\\%"
    if bold:
        return f"\\textbf{{{formatted}}}"
    return formatted


def format_usage_value(value: float | None) -> str:
    if value is None:
        return MISSING_VALUE
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def workflow_sort_key(workflow: str) -> tuple[int, list[Any]]:
    try:
        index = WORKFLOW_ORDER.index(workflow)
    except ValueError:
        index = len(WORKFLOW_ORDER)
    return (index, natural_sort_key(workflow))


def workflow_label(workflow: str) -> str:
    return WORKFLOW_LABELS.get(workflow, workflow.replace("_", " ").title())


def llm_label(model: str) -> str:
    if not model:
        return "unknown"
    name = model.split(":", maxsplit=1)[-1].split("/")[-1]
    return name.replace("-", " ").replace("_", " ").title()


def dataset_label(dataset: str) -> str:
    return dataset.replace("_", " ")


def latex_dataset_label_cell(dataset: str) -> str:
    label = dataset_label(dataset)
    label_lines = {
        "fictional character": ("fictional", "character"),
        "flight accident": ("flight", "accident"),
    }.get(label)
    if label_lines is None:
        return escape_latex(label)
    return (
        "\\shortstack{" + r"\\".join(escape_latex(line) for line in label_lines) + "}"
    )


def cleanup_output_dir(output_dir: Path, *, keep_paths: set[Path]) -> None:
    keep = {path.resolve() for path in keep_paths if path.exists()}
    for path in output_dir.iterdir():
        if path.is_file() and path.resolve() not in keep:
            path.unlink()


def latex_output_keep_paths(output_dir: Path, *current_paths: Path) -> set[Path]:
    keep_paths = set(current_paths)
    for stem in (DEFAULT_OUTPUT_STEM, DEFAULT_USAGE_OUTPUT_STEM):
        keep_paths.add(output_dir / f"{stem}.tex")
        keep_paths.add(output_dir / f"{stem}.pdf")
    return keep_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a formatted LaTeX table from saved metric JSON files."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help=(
            "Experiment YAML path or filename under configs/experiments. Used only "
            "when --results-root is not supplied. "
            f"Default: {DEFAULT_CONFIG_PATH}"
        ),
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        help="Directory containing experiment outputs and metric JSON files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help=("Output directory. Default: <results-root>/metric_tables/latex_table."),
    )
    parser.add_argument(
        "--table-type",
        choices=("metrics", "usage"),
        default="metrics",
        help="Table to generate. Default: metrics.",
    )
    parser.add_argument(
        "--output-stem",
        default=None,
        help=(
            "Output filename stem for .tex and .pdf files. Defaults to "
            f"{DEFAULT_OUTPUT_STEM} for metrics and {DEFAULT_USAGE_OUTPUT_STEM} "
            "for usage."
        ),
    )
    parser.add_argument(
        "--metric",
        action="append",
        choices=tuple(spec.metric_id for spec in METRIC_SPECS),
        help="Metric id to include. Can be passed multiple times. Default: all.",
    )
    parser.add_argument(
        "--usage-metric",
        action="append",
        choices=tuple(spec.usage_id for spec in USAGE_SPECS),
        help=(
            "Usage field to include when --table-type usage. Can be passed "
            "multiple times. Default: calls plus prompt/completion/total tokens."
        ),
    )
    parser.add_argument(
        "--score-scale",
        choices=("percent", "fraction"),
        default="percent",
        help="Render scores as percentages or 0-1 fractions. Default: percent.",
    )
    parser.add_argument(
        "--caption",
        default=None,
        help="Table caption. Default depends on --table-type.",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="LaTeX label. Default depends on --table-type.",
    )
    parser.set_defaults(compile_pdf=True)
    parser.add_argument(
        "--compile-pdf",
        action="store_true",
        dest="compile_pdf",
        help=(
            "Compile the .tex file to PDF using latexmk or pdflatex. This is "
            "enabled by default."
        ),
    )
    parser.add_argument(
        "--no-compile-pdf",
        action="store_false",
        dest="compile_pdf",
        help="Write only the .tex file and do not compile a PDF.",
    )
    return parser.parse_args()


def resolve_results_root(raw_results_root: Path | None, raw_config: str) -> Path:
    if raw_results_root is not None:
        return resolve_repo_path(raw_results_root)

    config_path = resolve_config_path(raw_config)
    config = load_experiment_config(config_path)
    return resolve_repo_path(config.output_root)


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


def resolve_output_dir(out_dir: Path | None, results_root: Path) -> Path:
    if out_dir is not None:
        return resolve_repo_path(out_dir)
    return results_root / "metric_tables" / "latex_table"


def discover_metric_paths(results_root: Path) -> list[Path]:
    paths: set[Path] = set()
    for suffix in KNOWN_METRIC_SUFFIXES:
        paths.update(results_root.rglob(f"*{suffix}.json"))
    return sorted(path for path in paths if path.is_file())


def load_experiment_summaries(metric_paths: list[Path]) -> list[ExperimentSummary]:
    summaries: dict[str, ExperimentSummary] = {}
    for metric_path in metric_paths:
        payload = load_json_object(metric_path)
        experiment_id = payload.get("experiment_result_id")
        if not isinstance(experiment_id, str) or not experiment_id:
            continue

        summary = summaries.get(experiment_id)
        if summary is None:
            summary = ExperimentSummary(
                experiment_result_id=experiment_id,
                dataset=str(payload.get("dataset") or payload.get("graph") or ""),
                graph=str(payload.get("graph") or payload.get("dataset") or ""),
                workflow=str(payload.get("workflow") or ""),
                llm_model=str(payload.get("llm_model") or ""),
                num_examples=as_positive_int(payload.get("num_examples")),
                result_path=str(payload.get("source_result_path") or ""),
            )
            summaries[experiment_id] = summary
        else:
            summary.dataset = summary.dataset or str(
                payload.get("dataset") or payload.get("graph") or ""
            )
            summary.graph = summary.graph or str(
                payload.get("graph") or payload.get("dataset") or ""
            )
            summary.workflow = summary.workflow or str(payload.get("workflow") or "")
            summary.llm_model = summary.llm_model or str(payload.get("llm_model") or "")
            summary.num_examples = max(
                summary.num_examples,
                as_positive_int(payload.get("num_examples")),
            )
            summary.result_path = summary.result_path or str(
                payload.get("source_result_path") or ""
            )

        for spec in metric_specs_for_payload(payload):
            value = as_float(payload.get(spec.mean_field))
            if value is None:
                continue
            summary.values[spec.metric_id] = value
        summary.source_files.add(relative_path(metric_path))

    return sorted(
        summaries.values(),
        key=lambda item: (
            natural_sort_key(item.dataset),
            natural_sort_key(series_for_summary(item, "experiment")),
            natural_sort_key(item.experiment_result_id),
        ),
    )


def load_usage_summaries(
    results_root: Path,
    *,
    summaries: list[ExperimentSummary],
) -> list[UsageSummary]:
    if summaries:
        return load_usage_summaries_from_experiments(results_root, summaries)
    return load_usage_summaries_from_result_paths(discover_result_paths(results_root))


def load_usage_summaries_from_experiments(
    results_root: Path,
    summaries: list[ExperimentSummary],
) -> list[UsageSummary]:
    usage_summaries = []
    seen_paths: set[Path] = set()
    for summary in summaries:
        result_path = resolve_result_path(summary, results_root)
        if result_path is None or result_path in seen_paths:
            continue
        seen_paths.add(result_path)
        usage = summarize_result_usage(result_path)
        if usage is None:
            continue
        usage_summaries.append(
            UsageSummary(
                experiment_result_id=summary.experiment_result_id,
                dataset=summary.dataset,
                graph=summary.graph,
                workflow=summary.workflow,
                llm_model=summary.llm_model,
                num_examples=usage["num_examples"],
                values=usage["values"],
                source_file=relative_path(result_path),
            )
        )
    return sorted_usage_summaries(usage_summaries)


def load_usage_summaries_from_result_paths(paths: list[Path]) -> list[UsageSummary]:
    usage_summaries = []
    for path in paths:
        metadata = infer_result_metadata(path)
        if metadata is None:
            continue
        usage = summarize_result_usage(path)
        if usage is None:
            continue
        usage_summaries.append(
            UsageSummary(
                experiment_result_id=metadata["experiment_result_id"],
                dataset=metadata["dataset"],
                graph=metadata["dataset"],
                workflow=metadata["workflow"],
                llm_model=metadata["llm_model"],
                num_examples=usage["num_examples"],
                values=usage["values"],
                source_file=relative_path(path),
            )
        )
    return sorted_usage_summaries(usage_summaries)


def sorted_usage_summaries(summaries: list[UsageSummary]) -> list[UsageSummary]:
    return sorted(
        summaries,
        key=lambda item: (
            natural_sort_key(item.dataset),
            workflow_sort_key(item.workflow),
            natural_sort_key(llm_label(item.llm_model)),
            natural_sort_key(item.experiment_result_id),
        ),
    )


def resolve_result_path(summary: ExperimentSummary, results_root: Path) -> Path | None:
    candidates = []
    if summary.result_path:
        raw_path = Path(summary.result_path)
        candidates.append(raw_path if raw_path.is_absolute() else REPO_ROOT / raw_path)
    if summary.dataset and summary.experiment_result_id:
        candidates.append(
            results_root / summary.dataset / f"{summary.experiment_result_id}.json"
        )
    if summary.experiment_result_id:
        candidates.extend(results_root.rglob(f"{summary.experiment_result_id}.json"))

    for candidate in candidates:
        if candidate.is_file() and not is_metric_json_path(candidate):
            return candidate.resolve()
    return None


def summarize_result_usage(path: Path) -> dict[str, Any] | None:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict) and isinstance(payload.get("results"), list):
        rows = payload["results"]
    else:
        return None

    values = {spec.usage_id: 0.0 for spec in USAGE_SPECS}
    usage_rows = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        usage = row.get("llm_usage")
        if not isinstance(usage, dict):
            continue
        usage_rows += 1
        for spec in USAGE_SPECS:
            value = as_float(usage.get(spec.usage_id))
            if value is not None:
                values[spec.usage_id] += value

    if usage_rows == 0:
        return None
    return {"num_examples": len(rows), "values": values}


def discover_result_paths(results_root: Path) -> list[Path]:
    return sorted(
        path
        for path in results_root.rglob("*.json")
        if path.is_file() and "_answers_" in path.stem and not is_metric_json_path(path)
    )


def is_metric_json_path(path: Path) -> bool:
    return any(path.stem.endswith(suffix) for suffix in KNOWN_METRIC_SUFFIXES)


def infer_result_metadata(path: Path) -> dict[str, str] | None:
    dataset = path.parent.name
    prefix = f"{dataset}_answers_"
    if not path.stem.startswith(prefix):
        return None
    raw_tail = path.stem[len(prefix) :]
    timestamp_match = re.search(r"_(\d{8}_\d{6})$", raw_tail)
    if timestamp_match is None:
        return None
    tail = raw_tail[: timestamp_match.start()]
    workflows = sorted(WORKFLOW_LABELS, key=len, reverse=True)
    for workflow in workflows:
        workflow_prefix = f"{workflow}_"
        if tail.startswith(workflow_prefix):
            model_slug = tail[len(workflow_prefix) :]
            return {
                "experiment_result_id": path.stem,
                "dataset": dataset,
                "workflow": workflow,
                "llm_model": llm_model_from_filename_slug(model_slug),
            }
    return None


def llm_model_from_filename_slug(model_slug: str) -> str:
    for provider in ("qwen", "deepseek"):
        prefix = f"{provider}-"
        if model_slug.startswith(prefix):
            return f"openrouter:{provider}/{model_slug[len(prefix) :]}"
    return model_slug


def load_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def metric_specs_for_payload(payload: dict[str, Any]) -> list[MetricSpec]:
    source_metric = str(payload.get("metric") or "")
    return [spec for spec in METRIC_SPECS if spec.source_metric == source_metric]


def selected_metric_specs(selected_metric_ids: set[str]) -> tuple[MetricSpec, ...]:
    return tuple(
        spec
        for spec in METRIC_SPECS
        if not selected_metric_ids or spec.metric_id in selected_metric_ids
    )


def selected_usage_specs(selected_usage_ids: set[str]) -> tuple[UsageSpec, ...]:
    return tuple(
        spec
        for spec in USAGE_SPECS
        if not selected_usage_ids or spec.usage_id in selected_usage_ids
    )


def build_table_rows(
    summaries: list[ExperimentSummary],
    *,
    group_by: str,
    selected_metric_ids: set[str],
    include_overall: bool,
) -> list[TableRow]:
    metric_specs = selected_metric_specs(selected_metric_ids)
    rows = rows_for_summaries(
        summaries,
        metric_specs=metric_specs,
        group_by=group_by,
        force_dataset=None,
    )
    if include_overall:
        rows.extend(
            rows_for_summaries(
                summaries,
                metric_specs=metric_specs,
                group_by=group_by,
                force_dataset="overall",
            )
        )
    return sorted(
        rows,
        key=lambda row: (
            row.dataset == "overall",
            natural_sort_key(row.dataset),
            natural_sort_key(row.series),
            natural_sort_key(row.run_label),
        ),
    )


def rows_for_summaries(
    summaries: list[ExperimentSummary],
    *,
    metric_specs: tuple[MetricSpec, ...],
    group_by: str,
    force_dataset: str | None,
) -> list[TableRow]:
    grouped: dict[tuple[str, str, str], list[ExperimentSummary]] = defaultdict(list)
    for summary in summaries:
        dataset = force_dataset or summary.dataset or summary.graph or "unknown"
        series = series_for_summary(summary, group_by)
        run_label = run_label_for_summary(summary, group_by)
        grouped[(dataset, series, run_label)].append(summary)

    rows = []
    for (dataset, series, run_label), group in grouped.items():
        row = aggregate_group(
            dataset=dataset,
            series=series,
            run_label=run_label,
            summaries=group,
            metric_specs=metric_specs,
        )
        if any(value is not None for value in row.values.values()):
            rows.append(row)
    return rows


def aggregate_group(
    *,
    dataset: str,
    series: str,
    run_label: str,
    summaries: list[ExperimentSummary],
    metric_specs: tuple[MetricSpec, ...],
) -> TableRow:
    accumulators = {spec.metric_id: ValueAccumulator() for spec in metric_specs}
    source_files: set[str] = set()
    experiment_ids: set[str] = set()
    total_examples = 0

    for summary in summaries:
        experiment_ids.add(summary.experiment_result_id)
        total_examples += max(summary.num_examples, 0)
        source_files.update(summary.source_files)
        weight = max(summary.num_examples, 1)
        for spec in metric_specs:
            value = summary.values.get(spec.metric_id)
            if value is not None:
                accumulators[spec.metric_id].add(value, weight)

    return TableRow(
        dataset=dataset,
        series=series,
        run_label=run_label,
        run_count=len(experiment_ids),
        num_examples=total_examples,
        values={
            spec.metric_id: accumulators[spec.metric_id].mean for spec in metric_specs
        },
        source_files=tuple(sorted(source_files)),
    )


def series_for_summary(summary: ExperimentSummary, group_by: str) -> str:
    if group_by == "llm":
        return display_llm_model(summary.llm_model)
    if group_by == "workflow":
        return display_identifier(summary.workflow)
    if group_by == "workflow_llm":
        return " / ".join(
            part
            for part in (
                display_identifier(summary.workflow),
                display_llm_model(summary.llm_model),
            )
            if part
        )

    return " / ".join(
        part
        for part in (
            display_identifier(summary.workflow),
            display_llm_model(summary.llm_model),
            display_timestamp(extract_timestamp(summary.experiment_result_id)),
        )
        if part
    )


def run_label_for_summary(summary: ExperimentSummary, group_by: str) -> str:
    if group_by == "experiment":
        return display_timestamp(extract_timestamp(summary.experiment_result_id))
    return ""


def extract_timestamp(experiment_result_id: str) -> str:
    match = re.search(r"_(\d{8}_\d{6})$", experiment_result_id)
    if match is None:
        return experiment_result_id
    return match.group(1)


def display_timestamp(raw_timestamp: str) -> str:
    match = re.fullmatch(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", raw_timestamp)
    if match is None:
        return raw_timestamp
    year, month, day, hour, minute, _second = match.groups()
    return f"{year}-{month}-{day} {hour}:{minute}"


def display_llm_model(model: str) -> str:
    if not model:
        return "unknown"
    name = model.split(":", maxsplit=1)[-1]
    name = name.split("/")[-1]
    return name


def display_identifier(value: str) -> str:
    if not value:
        return "unknown"
    return value


def render_latex_table(
    rows: list[TableRow],
    *,
    metric_specs: tuple[MetricSpec, ...],
    group_by: str,
    caption: str,
    label: str,
    score_scale: str,
    bold_best: bool,
) -> str:
    metric_specs = metric_specs_with_row_values(rows, metric_specs)
    best_values = best_values_by_dataset(rows, metric_specs) if bold_best else {}
    metric_alignment = "r" * len(metric_specs)
    column_spec = f"llrr{metric_alignment}"
    header = latex_header(metric_specs, group_by)
    body = [
        latex_row(
            row,
            metric_specs=metric_specs,
            best_values=best_values,
            score_scale=score_scale,
        )
        for row in rows
    ]

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\linewidth}{!}{%",
        f"\\begin{{tabular}}{{{column_spec}}}",
        "\\toprule",
        header,
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        f"\\caption{{{escape_latex(caption)}}}",
        f"\\label{{{label}}}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


def render_standalone_latex_document(table_tex: str) -> str:
    return "\n".join(
        [
            "\\documentclass{article}",
            "\\usepackage[T1]{fontenc}",
            "\\usepackage[utf8]{inputenc}",
            "\\usepackage[margin=0.8in]{geometry}",
            "\\usepackage{caption}",
            "\\usepackage{graphicx}",
            "\\usepackage{hhline}",
            "\\usepackage{multirow}",
            "\\begin{document}",
            table_tex.rstrip(),
            "\\end{document}",
            "",
        ]
    )


def compile_pdf(tex_path: Path) -> Path:
    latexmk = shutil.which("latexmk")
    if latexmk is not None:
        command = [
            latexmk,
            "-pdf",
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-outdir={tex_path.parent}",
            str(tex_path),
        ]
    else:
        pdflatex = shutil.which("pdflatex")
        if pdflatex is None:
            raise SystemExit(
                "No LaTeX compiler found. Install latexmk or pdflatex, or omit "
                "--compile-pdf and render the standalone .tex elsewhere."
            )
        command = [
            pdflatex,
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={tex_path.parent}",
            str(tex_path),
        ]

    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=latex_compile_env(),
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        details = "\n".join(
            part
            for part in (
                completed.stdout.strip(),
                completed.stderr.strip(),
            )
            if part
        )
        raise SystemExit(f"LaTeX compilation failed:\n{details}")
    cleanup_latex_aux_files(tex_path)
    return tex_path.with_suffix(".pdf")


def latex_compile_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("LC_ALL", "LC_CTYPE", "LANG"):
        if env.get(key) in {None, "", "C.UTF-8"}:
            env[key] = "en_US.UTF-8"
    return env


def cleanup_latex_aux_files(tex_path: Path) -> None:
    for suffix in LATEX_AUX_SUFFIXES:
        path = tex_path.with_suffix(suffix)
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def latex_header(metric_specs: tuple[MetricSpec, ...], group_by: str) -> str:
    series_title = {
        "experiment": "Experiment",
        "llm": "LLM",
        "workflow": "Workflow",
        "workflow_llm": "Workflow / LLM",
    }[group_by]
    metric_titles = " & ".join(escape_latex(spec.title) for spec in metric_specs)
    return f"Graph & {series_title} & Runs & N & {metric_titles} \\\\"


def latex_row(
    row: TableRow,
    *,
    metric_specs: tuple[MetricSpec, ...],
    best_values: dict[tuple[str, str], float],
    score_scale: str,
) -> str:
    cells = [
        escape_latex(display_dataset(row.dataset)),
        escape_latex(row.series),
        str(row.run_count),
        str(row.num_examples),
    ]
    for spec in metric_specs:
        value = row.values.get(spec.metric_id)
        formatted = format_metric_value(value, score_scale=score_scale)
        if should_bold_value(
            row.dataset,
            spec.metric_id,
            value,
            best_values,
        ):
            formatted = f"\\textbf{{{formatted}}}"
        cells.append(formatted)
    return " & ".join(cells) + " \\\\"


def best_values_by_dataset(
    rows: list[TableRow],
    metric_specs: tuple[MetricSpec, ...],
) -> dict[tuple[str, str], float]:
    best: dict[tuple[str, str], float] = {}
    for row in rows:
        for spec in metric_specs:
            value = row.values.get(spec.metric_id)
            if value is None:
                continue
            key = (row.dataset, spec.metric_id)
            if key not in best or value > best[key]:
                best[key] = value
    return best


def should_bold_value(
    dataset: str,
    metric_id: str,
    value: float | None,
    best_values: dict[tuple[str, str], float],
) -> bool:
    if value is None:
        return False
    best = best_values.get((dataset, metric_id))
    return best is not None and abs(value - best) < 1e-12


def format_metric_value(value: float | None, *, score_scale: str) -> str:
    if value is None:
        return MISSING_VALUE
    if score_scale == "fraction":
        return f"{value:.3f}"
    return f"{value * 100:.1f}"


def table_to_json(
    rows: list[TableRow],
    *,
    metric_specs: tuple[MetricSpec, ...],
    results_root: Path,
    group_by: str,
    score_scale: str,
) -> dict[str, Any]:
    metric_specs = metric_specs_with_row_values(rows, metric_specs)
    return {
        "results_root": relative_path(results_root),
        "group_by": group_by,
        "score_scale": score_scale,
        "metrics": [
            {
                "metric_id": spec.metric_id,
                "source_metric": spec.source_metric,
                "title": spec.title,
                "mean_field": spec.mean_field,
            }
            for spec in metric_specs
        ],
        "rows": [
            {
                "dataset": row.dataset,
                "series": row.series,
                "runs": row.run_count,
                "num_examples": row.num_examples,
                "values": {
                    spec.metric_id: row.values.get(spec.metric_id)
                    for spec in metric_specs
                },
                "source_files": list(row.source_files),
            }
            for row in rows
        ],
    }


def metric_specs_with_row_values(
    rows: list[TableRow],
    metric_specs: tuple[MetricSpec, ...],
) -> tuple[MetricSpec, ...]:
    metric_ids = {
        metric_id
        for row in rows
        for metric_id, value in row.values.items()
        if value is not None
    }
    return tuple(spec for spec in metric_specs if spec.metric_id in metric_ids)


def as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def as_positive_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, float) and value > 0:
        return int(value)
    return 0


def display_dataset(value: str) -> str:
    if value == "overall":
        return "Overall"
    return value.replace("_", " ").title()


def escape_latex(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in value)


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def natural_sort_key(value: str) -> list[Any]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    ]


if __name__ == "__main__":
    main()
