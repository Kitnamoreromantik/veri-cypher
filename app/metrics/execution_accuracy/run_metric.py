"""Run execution accuracy over saved experiment-result JSON files.
uv run python app/metrics/execution_accuracy/run_metric.py --config configs/experiments/cypherbench_sweep.yaml --dry-run
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = REPO_ROOT / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from experiment_config import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    ExperimentCase,
    expand_experiment_cases,
    load_experiment_config,
)
from memgraph_lifecycle import ensure_memgraph_running, load_graph_data  # noqa: E402
from metrics.answer_denotation.metric import answer_denotation_result  # noqa: E402
from metrics.execution_accuracy.metric import (  # noqa: E402
    MemgraphQueryRunner,
    execution_accuracy_result,
)
from metrics.runner_utils import get_from_template, load_ground_truth_examples  # noqa: E402

METRIC_SUFFIX = "_execution_accuracy"
KNOWN_METRIC_SUFFIXES = (
    "_execution_accuracy",
    "_executable",
    "_provenance_subgraph_jaccard_similarity",
    "_answer_denotation",
    "_answer_set_f1",
    "_llm_answer_judge",
)


def main() -> None:
    args = parse_args()
    config_path = resolve_config_path(args.config)
    config = load_experiment_config(config_path)
    cases = expand_experiment_cases(
        config,
        only_datasets=args.dataset,
        only_graphs=args.graph,
        only_llms=args.llm,
        only_workflows=args.workflow,
        limit=args.limit,
    )

    if not cases:
        raise SystemExit("No experiment cases matched the provided config and filters.")

    jobs = collect_jobs(cases, force=args.force)
    if args.dry_run:
        print_dry_run(jobs)
        return
    if not jobs:
        print(
            "No pending execution-accuracy files. Existing metric outputs were skipped."
        )
        return

    runner: MemgraphQueryRunner | None = None
    if not args.from_saved_answers:
        ensure_memgraph_running(config.runtime.memgraph)
        runner = MemgraphQueryRunner(
            host=config.runtime.memgraph.host,
            port=config.runtime.memgraph.port,
        )

    loaded_graph_key: tuple[str, str] | None = None
    completed = 0
    skipped = 0
    for case, source_path, output_path in jobs:
        if output_path.exists() and not args.force:
            skipped += 1
            continue

        if not args.from_saved_answers:
            graph_key = (case.graph.name, case.graph.graph_data_path)
            if graph_key != loaded_graph_key:
                load_graph_data(config.runtime.memgraph, case.graph)
                loaded_graph_key = graph_key

        if args.from_saved_answers:
            print(f"Calculating execution accuracy from saved answers: {source_path}")
        else:
            print(f"Calculating execution accuracy: {source_path}")
        evaluate_result_file(
            source_path=source_path,
            output_path=output_path,
            case=case,
            config_path=config_path,
            runner=runner,
            timeout=args.timeout,
            from_saved_answers=args.from_saved_answers,
        )
        completed += 1

    print(
        f"Execution-accuracy metric complete. Written: {completed}, skipped: {skipped}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run execution accuracy over saved benchmark result JSON files."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help=(
            "Experiment YAML path or filename under configs/experiments. "
            f"Default: {DEFAULT_CONFIG_PATH}"
        ),
    )
    parser.add_argument("--dataset", action="append", help="Dataset axis filter.")
    parser.add_argument("--graph", action="append", help="Graph axis filter.")
    parser.add_argument("--llm", action="append", help="LLM axis filter.")
    parser.add_argument("--workflow", action="append", help="Workflow axis filter.")
    parser.add_argument("--limit", type=int, help="Limit expanded experiment cases.")
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Query timeout value passed to the metric runner interface.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recalculate metric outputs even when they already exist.",
    )
    parser.add_argument(
        "--from-saved-answers",
        action="store_true",
        help=(
            "Compute execution-accuracy-shaped exact-match scores from saved "
            "expected_answer/predicted_answer fields instead of executing Cypher. "
            "This mode does not start Memgraph."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print result files that would be evaluated without touching Memgraph.",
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


def collect_jobs(
    cases: list[ExperimentCase],
    *,
    force: bool,
) -> list[tuple[ExperimentCase, Path, Path]]:
    jobs: list[tuple[ExperimentCase, Path, Path]] = []
    for case in cases:
        for source_path in find_result_files(case):
            output_path = metric_output_path(source_path)
            if output_path.exists() and not force:
                print(f"Skipping existing metric output: {output_path}")
                continue
            jobs.append((case, source_path, output_path))
    return jobs


def find_result_files(case: ExperimentCase) -> list[Path]:
    output_template = resolve_repo_path(case.output_path)
    result_dir = output_template.parent
    if not result_dir.is_dir():
        print(f"No result directory for case '{case.label()}': {result_dir}")
        return []

    pattern = f"{output_template.stem}_*.json"
    return sorted(
        path for path in result_dir.glob(pattern) if is_experiment_result_file(path)
    )


def is_experiment_result_file(path: Path) -> bool:
    if not path.is_file():
        return False
    return not path.stem.endswith(KNOWN_METRIC_SUFFIXES)


def metric_output_path(source_path: Path) -> Path:
    return source_path.with_name(f"{source_path.stem}{METRIC_SUFFIX}.json")


def evaluate_result_file(
    *,
    source_path: Path,
    output_path: Path,
    case: ExperimentCase,
    config_path: Path,
    runner: MemgraphQueryRunner | None,
    timeout: int,
    from_saved_answers: bool = False,
) -> None:
    with source_path.open("r", encoding="utf-8") as file:
        examples = json.load(file)
    if not isinstance(examples, list):
        raise ValueError(f"Expected a JSON list in result file: {source_path}")
    ground_truth_examples = load_ground_truth_examples(case.dataset.input_path, REPO_ROOT)

    rows: list[dict[str, Any]] = []
    scores: list[float] = []
    for index, example in enumerate(tqdm(examples, desc=source_path.stem), start=1):
        from_template = get_from_template(example, ground_truth_examples, index - 1)
        if not isinstance(example, dict):
            result = {
                "score": 0.0,
                "target_error": "Example is not a JSON object",
                "pred_error": None,
                "target_seconds": None,
                "pred_seconds": None,
            }
            question = None
            expected_code = None
            predicted_code = None
        else:
            expected_code = example.get("expected_code")
            predicted_code = example.get("predicted_code")
            if from_saved_answers:
                expected_answer = example.get("expected_answer", example.get("answer"))
                predicted_answer = example.get("predicted_answer")
                result = execution_accuracy_from_saved_answers(
                    expected_answer=expected_answer,
                    predicted_answer=predicted_answer,
                    expected_code=expected_code,
                )
            else:
                if runner is None:
                    raise ValueError(
                        "A Memgraph query runner is required unless "
                        "--from-saved-answers is used."
                    )
                metric_result = execution_accuracy_result(
                    pred_cypher=predicted_code,
                    target_cypher=expected_code,
                    query_runner=runner,
                    timeout=timeout,
                )
                result = metric_result.to_dict()
            question = example.get("question")

        scores.append(float(result["score"]))
        rows.append(
            {
                "example_index": index,
                "question": question,
                "from_template": from_template,
                "expected_code": expected_code,
                "predicted_code": predicted_code,
                "execution_accuracy": result["score"],
                "target_seconds": result["target_seconds"],
                "pred_seconds": result["pred_seconds"],
                "target_error": result["target_error"],
                "pred_error": result["pred_error"],
            }
        )

    mean_score = sum(scores) / len(scores) if scores else 0.0
    payload = {
        "metric": "execution_accuracy",
        "metric_version": 2 if from_saved_answers else 1,
        "calculation_mode": (
            "saved_answers" if from_saved_answers else "cypher_execution"
        ),
        "from_saved_answers": from_saved_answers,
        "calculated_at": datetime.now(timezone.utc).isoformat(),
        "experiment_result_id": source_path.stem,
        "source_result_path": relative_path_text(source_path),
        "config_path": relative_path_text(config_path),
        "dataset": case.dataset.name,
        "graph": case.graph.name,
        "workflow": case.workflow,
        "llm_model": case.llm_model,
        "num_examples": len(rows),
        "mean_execution_accuracy": mean_score,
        "accuracy_percent": mean_score * 100,
        "results": rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
    print(f"Wrote metric output: {output_path}")


def execution_accuracy_from_saved_answers(
    *,
    expected_answer: Any,
    predicted_answer: Any,
    expected_code: str | None,
) -> dict[str, Any]:
    """Return execution-accuracy-shaped fields from saved answer denotations."""
    result = answer_denotation_result(
        expected_answer=expected_answer,
        predicted_answer=predicted_answer,
        expected_code=expected_code,
    )
    return {
        "score": result.answer_exact_match_norm,
        "target_seconds": 0.0,
        "pred_seconds": 0.0,
        "target_error": result.expected_error,
        "pred_error": result.predicted_error,
    }


def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def relative_path_text(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def print_dry_run(jobs: list[tuple[ExperimentCase, Path, Path]]) -> None:
    if not jobs:
        print("Dry run: no pending result files found.")
        return
    print("Dry run: pending execution-accuracy jobs:")
    for case, source_path, output_path in jobs:
        print(f"- {case.label()}")
        print(f"  input:  {source_path}")
        print(f"  output: {output_path}")


if __name__ == "__main__":
    main()
