"""CLI for CypherBench error-distribution analysis.

By default this writes one JSON report with both per-experiment summary rows and
per-example details. Use --inspect-with-llm to run the optional second-pass LLM
inspector over samples that need semantic review.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = REPO_ROOT / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from experiment_config import load_experiment_config, slugify_model  # noqa: E402
from error_analysis.analyzer import analyze_result_paths  # noqa: E402
from error_analysis.grouping import (  # noqa: E402
    ExperimentResultGroup,
    default_error_analysis_dir,
    group_result_paths_by_experiment,
    result_file_info,
)
from error_analysis.inspector import (  # noqa: E402
    DEFAULT_INSPECTOR_MODEL,
    inspect_analyses_sync,
)
from error_analysis.io import (  # noqa: E402
    discover_result_paths,
    load_manual_annotations,
    load_sidecars,
    result_metadata,
)
from error_analysis.reports import (  # noqa: E402
    build_report,
    print_summary,
    write_annotation_template,
    write_report_json,
)
from error_analysis.schema import load_graph_schema  # noqa: E402


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config) if args.config else None
    inputs = list(args.inputs)
    if not inputs and config is not None:
        inputs = [config.output_root]
    if not inputs:
        raise SystemExit("Provide result inputs or --config.")

    result_paths = filter_result_paths(
        discover_result_paths(inputs),
        only_datasets=args.dataset,
        only_graphs=args.graph,
        only_llms=args.llm,
        only_workflows=args.workflow,
    )
    if not result_paths:
        raise SystemExit("No raw experiment result JSON files found.")

    manual_annotations = load_manual_annotations(args.manual_labels)

    if args.per_experiment:
        if args.output:
            raise SystemExit("--output is not compatible with --per-experiment.")
        if args.annotation_template:
            raise SystemExit(
                "--annotation-template is not compatible with --per-experiment. "
                "Use --write-annotation-template instead."
            )
        groups = group_result_paths_by_experiment(
            result_paths,
            gap=timedelta(minutes=args.experiment_gap_minutes),
        )
        if args.limit is not None:
            groups = groups[: args.limit]
        output_dir = resolve_output_dir(args.out_dir, config.output_root if config else None)
        if args.dry_run:
            print_per_experiment_dry_run(groups, output_dir, force=args.force)
            return
        run_per_experiment_reports(
            groups,
            output_dir=output_dir,
            schema_dir=args.schema_dir,
            manual_annotations=manual_annotations,
            args=args,
        )
        return

    if args.limit is not None:
        result_paths = result_paths[: args.limit]
    output_path = resolve_output_path(args.output, args.out_dir)
    if args.dry_run:
        print_single_report_dry_run(result_paths, output_path, force=args.force)
        return
    if output_path.exists() and not args.force:
        print(f"Skipping existing report: {output_path}")
        return

    analyses, report = build_analysis_report(
        result_paths,
        schema_dir=args.schema_dir,
        manual_annotations=manual_annotations,
        args=args,
        report_id=None,
    )
    write_report_json(report, output_path)
    if args.annotation_template:
        write_annotation_template(analyses, args.annotation_template)
    elif args.write_annotation_template:
        write_annotation_template(
            analyses,
            output_path.with_name("annotation_template.csv"),
        )

    print_summary(report.summary)
    print(f"\nWrote report: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze multi-label Cypher error categories across saved experiment "
            "answer JSON files."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help=(
            "Raw answer JSON files, directories, or glob patterns. Metric sidecar "
            "files are ignored automatically. Optional when --config is provided."
        ),
    )
    parser.add_argument(
        "--config",
        help=(
            "Experiment YAML path. When inputs are omitted, the config's "
            "experiment.output_root is analyzed."
        ),
    )
    parser.add_argument("--dataset", action="append", help="Dataset axis filter.")
    parser.add_argument("--graph", action="append", help="Graph axis filter.")
    parser.add_argument("--llm", action="append", help="LLM/model filter.")
    parser.add_argument("--workflow", action="append", help="Workflow filter.")
    parser.add_argument("--limit", type=int, help="Limit result files or groups.")
    parser.add_argument(
        "--schema-dir",
        type=Path,
        default=REPO_ROOT / "data/benchmarks/CypherBench/memgraph_parsed_schemas",
        help="Directory containing per-graph *_nodes_schema_llm.txt files.",
    )
    parser.add_argument(
        "--manual-labels",
        type=Path,
        help=(
            "Optional annotation CSV. Columns: experiment_result_id, "
            "example_index, manual_labels, notes."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="JSON report path. Default: <out-dir>/error_distribution_report.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help=(
            "Output directory. In single-report mode, writes "
            "error_distribution_report.json. In --per-experiment mode, writes "
            "one error_analysis_<workflow>_<model>_<timestamp>.json per group."
        ),
    )
    parser.add_argument(
        "--annotation-template",
        type=Path,
        help="Optional CSV path for rows that still need manual review.",
    )
    parser.add_argument(
        "--write-annotation-template",
        action="store_true",
        help="Write annotation_template.csv beside the JSON report.",
    )
    parser.add_argument(
        "--use-candidates-as-labels",
        action="store_true",
        help=(
            "Include heuristic semantic candidate labels in final counts. Use only "
            "for rough exploration; manual or LLM-inspected labels are preferred."
        ),
    )
    parser.add_argument(
        "--inspect-with-llm",
        action="store_true",
        help="Run the LLM inspector over incorrect samples that need review.",
    )
    parser.add_argument(
        "--inspector-model",
        default=DEFAULT_INSPECTOR_MODEL,
        help=f"LLM inspector model. Default: {DEFAULT_INSPECTOR_MODEL}",
    )
    parser.add_argument(
        "--max-inspections",
        type=int,
        help="Limit LLM-inspected examples for testing/cost control.",
    )
    parser.add_argument(
        "--llm-timeout",
        type=int,
        default=120,
        help="Timeout in seconds for each inspector LLM request.",
    )
    parser.add_argument(
        "--llm-retries",
        type=int,
        default=3,
        help="Retry attempts for each inspector LLM request.",
    )
    parser.add_argument(
        "--per-experiment",
        action="store_true",
        help=(
            "Write one report per workflow/model/run, aggregated across graph "
            "result files in the same run cluster."
        ),
    )
    parser.add_argument(
        "--experiment-gap-minutes",
        type=int,
        default=10,
        help=(
            "Maximum gap between graph result timestamps to treat them as the "
            "same experiment run. Default: 10."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing error-analysis reports.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned reports without writing files or calling the LLM.",
    )
    return parser.parse_args()


def resolve_output_path(output: Path | None, out_dir: Path | None) -> Path:
    if output is not None:
        return output
    if out_dir is not None:
        return out_dir / "error_distribution_report.json"
    return Path("error_distribution_report.json")


def resolve_output_dir(out_dir: Path | None, config_output_root: str | None) -> Path:
    if out_dir is not None:
        return out_dir
    return default_error_analysis_dir(config_output_root)


def run_per_experiment_reports(
    groups: list[ExperimentResultGroup],
    *,
    output_dir: Path,
    schema_dir: Path,
    manual_annotations,
    args: argparse.Namespace,
) -> None:
    written = 0
    skipped = 0
    for group in groups:
        output_path = output_dir / group.output_name
        if output_path.exists() and not args.force:
            print(f"Skipping existing report: {output_path}")
            skipped += 1
            continue

        analyses, report = build_analysis_report(
            list(group.paths),
            schema_dir=schema_dir,
            manual_annotations=manual_annotations,
            args=args,
            report_id=group.report_id,
        )
        write_report_json(report, output_path)
        if args.write_annotation_template:
            write_annotation_template(
                analyses,
                output_path.with_name(f"{output_path.stem}_annotation_template.csv"),
            )
        print_summary(report.summary)
        print(f"\nWrote report: {output_path}")
        written += 1

    print(f"\nError analysis complete. Written: {written}, skipped: {skipped}")


def build_analysis_report(
    result_paths: list[Path],
    *,
    schema_dir: Path,
    manual_annotations,
    args: argparse.Namespace,
    report_id: str | None,
):
    analyses = analyze_result_paths(
        result_paths,
        schema_dir=schema_dir,
        manual_annotations=manual_annotations,
        use_candidates_as_labels=args.use_candidates_as_labels,
    )

    schemas_by_graph = load_schemas_for_analyses(analyses, schema_dir)
    if args.inspect_with_llm:
        analyses = inspect_analyses_sync(
            analyses,
            schemas_by_graph=schemas_by_graph,
            model_id=args.inspector_model,
            max_examples=args.max_inspections,
            timeout_seconds=args.llm_timeout,
            max_retries=args.llm_retries,
            use_candidates_as_labels=args.use_candidates_as_labels,
        )

    report = build_report(
        analyses,
        inspector_enabled=args.inspect_with_llm,
        inspector_model=args.inspector_model if args.inspect_with_llm else None,
        report_id=report_id,
        source_paths=[str(path) for path in result_paths],
    )
    return analyses, report


def filter_result_paths(
    result_paths: list[Path],
    *,
    only_datasets: list[str] | None,
    only_graphs: list[str] | None,
    only_llms: list[str] | None,
    only_workflows: list[str] | None,
) -> list[Path]:
    return [
        path
        for path in result_paths
        if result_path_matches(
            path,
            only_datasets=only_datasets,
            only_graphs=only_graphs,
            only_llms=only_llms,
            only_workflows=only_workflows,
        )
    ]


def result_path_matches(
    path: Path,
    *,
    only_datasets: list[str] | None,
    only_graphs: list[str] | None,
    only_llms: list[str] | None,
    only_workflows: list[str] | None,
) -> bool:
    metadata = result_metadata(path, load_sidecars(path))
    info = result_file_info(path)
    dataset = metadata.get("dataset") or metadata.get("graph") or path.parent.name
    graph = metadata.get("graph") or path.parent.name
    workflow = metadata.get("workflow") or (info.workflow if info else "")
    llm_model = metadata.get("llm_model") or ""
    llm_slug = info.llm_slug if info else slugify_model(llm_model)

    if only_datasets and dataset not in set(only_datasets):
        return False
    if only_graphs and graph not in set(only_graphs):
        return False
    if only_workflows and workflow not in set(only_workflows):
        return False
    if only_llms:
        requested_slugs = {slugify_model(value) for value in only_llms}
        requested_raw = set(only_llms)
        if llm_model not in requested_raw and llm_slug not in requested_slugs:
            return False
    return True


def print_per_experiment_dry_run(
    groups: list[ExperimentResultGroup],
    output_dir: Path,
    *,
    force: bool,
) -> None:
    print(f"Dry-run: {len(groups)} per-experiment error-analysis reports")
    for group in groups:
        output_path = output_dir / group.output_name
        status = "overwrite" if output_path.exists() and force else "write"
        if output_path.exists() and not force:
            status = "skip existing"
        print(f"\n{status}: {output_path}")
        for path in group.paths:
            print(f"  input: {path}")


def print_single_report_dry_run(
    result_paths: list[Path],
    output_path: Path,
    *,
    force: bool,
) -> None:
    status = "overwrite" if output_path.exists() and force else "write"
    if output_path.exists() and not force:
        status = "skip existing"
    print(f"Dry-run: {status}: {output_path}")
    for path in result_paths:
        print(f"  input: {path}")


def load_schemas_for_analyses(analyses, schema_dir: Path):
    schemas = {}
    for analysis in analyses:
        if not analysis.graph or analysis.graph in schemas:
            continue
        schemas[analysis.graph] = load_graph_schema(schema_dir, analysis.graph)
    return schemas


if __name__ == "__main__":
    main()
