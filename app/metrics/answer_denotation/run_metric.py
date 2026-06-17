"""Run answer-denotation metrics over saved experiment-result JSON files.

uv run python app/metrics/answer_denotation/run_metric.py --config configs/experiments/cypherbench_sweep.yaml --dry-run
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
from metrics.answer_denotation.metric import answer_denotation_result  # noqa: E402
from metrics.runner_utils import get_from_template, load_ground_truth_examples  # noqa: E402

METRIC_SUFFIX = "_answer_denotation"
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
            "No pending answer-denotation metric files. Existing metric outputs were skipped."
        )
        return

    completed = 0
    skipped = 0
    for case, source_path, output_path in jobs:
        if output_path.exists() and not args.force:
            skipped += 1
            continue

        print(f"Calculating answer-denotation metrics: {source_path}")
        evaluate_result_file(
            source_path=source_path,
            output_path=output_path,
            case=case,
            config_path=config_path,
        )
        completed += 1

    print(
        f"Answer-denotation metrics complete. Written: {completed}, skipped: {skipped}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run normalized answer-denotation metrics over saved benchmark result JSON files."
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
        "--force",
        action="store_true",
        help="Recalculate metric outputs even when they already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print result files that would be evaluated.",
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
) -> None:
    with source_path.open("r", encoding="utf-8") as file:
        examples = json.load(file)
    if not isinstance(examples, list):
        raise ValueError(f"Expected a JSON list in result file: {source_path}")
    ground_truth_examples = load_ground_truth_examples(case.dataset.input_path, REPO_ROOT)

    rows: list[dict[str, Any]] = []
    exact_scores: list[float] = []
    cell_f1_scores: list[float] = []
    row_f1_scores: list[float] = []
    for index, example in enumerate(tqdm(examples, desc=source_path.stem), start=1):
        from_template = get_from_template(example, ground_truth_examples, index - 1)
        if not isinstance(example, dict):
            result = {
                "answer_exact_match_norm": 0.0,
                "answer_cell_f1_norm": 0.0,
                "answer_row_f1_norm": 0.0,
                "expected_error": "Example is not a JSON object",
                "predicted_error": None,
                "expected_row_count": None,
                "predicted_row_count": None,
                "expected_column_count": None,
                "predicted_column_count": None,
                "matched_row_count": None,
                "matched_cell_count": None,
                "order_matters": False,
            }
            question = None
            expected_answer = None
            predicted_answer = None
            expected_code = None
            predicted_code = None
        else:
            expected_answer = example.get("expected_answer", example.get("answer"))
            predicted_answer = example.get("predicted_answer")
            expected_code = example.get("expected_code", example.get("code"))
            predicted_code = example.get("predicted_code")
            metric_result = answer_denotation_result(
                expected_answer=expected_answer,
                predicted_answer=predicted_answer,
                expected_code=expected_code,
            )
            result = metric_result.to_dict()
            question = example.get("question")

        exact_scores.append(float(result["answer_exact_match_norm"]))
        cell_f1_scores.append(float(result["answer_cell_f1_norm"]))
        row_f1_scores.append(float(result["answer_row_f1_norm"]))
        rows.append(
            {
                "example_index": index,
                "question": question,
                "from_template": from_template,
                "expected_answer": expected_answer,
                "predicted_answer": predicted_answer,
                "expected_code": expected_code,
                "predicted_code": predicted_code,
                "answer_exact_match_norm": result["answer_exact_match_norm"],
                "answer_cell_f1_norm": result["answer_cell_f1_norm"],
                "answer_row_f1_norm": result["answer_row_f1_norm"],
                "expected_error": result["expected_error"],
                "predicted_error": result["predicted_error"],
                "expected_row_count": result["expected_row_count"],
                "predicted_row_count": result["predicted_row_count"],
                "expected_column_count": result["expected_column_count"],
                "predicted_column_count": result["predicted_column_count"],
                "matched_row_count": result["matched_row_count"],
                "matched_cell_count": result["matched_cell_count"],
                "order_matters": result["order_matters"],
            }
        )

    mean_exact = sum(exact_scores) / len(exact_scores) if exact_scores else 0.0
    mean_cell_f1 = (
        sum(cell_f1_scores) / len(cell_f1_scores) if cell_f1_scores else 0.0
    )
    mean_row_f1 = sum(row_f1_scores) / len(row_f1_scores) if row_f1_scores else 0.0
    payload = {
        "metric": "answer_denotation",
        "metric_version": 3,
        "calculated_at": datetime.now(timezone.utc).isoformat(),
        "experiment_result_id": source_path.stem,
        "source_result_path": relative_path_text(source_path),
        "config_path": relative_path_text(config_path),
        "dataset": case.dataset.name,
        "graph": case.graph.name,
        "workflow": case.workflow,
        "llm_model": case.llm_model,
        "num_examples": len(rows),
        "mean_answer_exact_match_norm": mean_exact,
        "answer_exact_match_norm_percent": mean_exact * 100,
        "mean_answer_cell_f1_norm": mean_cell_f1,
        "answer_cell_f1_norm_percent": mean_cell_f1 * 100,
        "mean_answer_row_f1_norm": mean_row_f1,
        "answer_row_f1_norm_percent": mean_row_f1 * 100,
        "results": rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
    print(f"Wrote metric output: {output_path}")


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
    print("Dry run: pending answer-denotation metric jobs:")
    for case, source_path, output_path in jobs:
        print(f"- {case.label()}")
        print(f"  input:  {source_path}")
        print(f"  output: {output_path}")


if __name__ == "__main__":
    main()
