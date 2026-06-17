"""Run LLM-as-a-judge answer metrics over saved experiment-result JSON files.

uv run python app/metrics/llm_answer_judge/run_metric.py --config configs/experiments/ifcbench_ac20.yaml --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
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
from metrics.llm_answer_judge.metric import (  # noqa: E402
    DEFAULT_JUDGE_MODEL,
    build_judge_model,
    llm_answer_judge_result,
)
from metrics.runner_utils import get_from_template, load_ground_truth_examples  # noqa: E402

METRIC_SUFFIX = "_llm_answer_judge"
KNOWN_METRIC_SUFFIXES = (
    "_execution_accuracy",
    "_executable",
    "_provenance_subgraph_jaccard_similarity",
    "_answer_denotation",
    "_answer_set_f1",
    "_llm_answer_judge",
)


def main() -> None:
    asyncio.run(async_main())


async def async_main() -> None:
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
        print_dry_run(jobs, judge_model=args.judge_model)
        return
    if not jobs:
        print(
            "No pending LLM-answer-judge metric files. Existing metric outputs were skipped."
        )
        return

    judge_model = build_judge_model(args.judge_model)
    completed = 0
    skipped = 0
    for case, source_path, output_path in jobs:
        if output_path.exists() and not args.force:
            skipped += 1
            continue

        print(f"Calculating LLM answer judge metric: {source_path}")
        await evaluate_result_file(
            source_path=source_path,
            output_path=output_path,
            case=case,
            config_path=config_path,
            judge_model=judge_model,
            judge_model_id=args.judge_model,
            max_retries=args.judge_retries,
            timeout_seconds=args.judge_timeout,
        )
        completed += 1

    print(
        f"LLM-answer-judge metric complete. Written: {completed}, skipped: {skipped}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LLM-as-a-judge answer correctness over saved benchmark result JSON files."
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
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"Provider-qualified judge model id. Default: {DEFAULT_JUDGE_MODEL}",
    )
    parser.add_argument(
        "--judge-retries",
        type=int,
        default=3,
        help="Maximum LLM judge invocation attempts per example.",
    )
    parser.add_argument(
        "--judge-timeout",
        type=int,
        default=120,
        help="Timeout in seconds for one LLM judge invocation.",
    )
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


async def evaluate_result_file(
    *,
    source_path: Path,
    output_path: Path,
    case: ExperimentCase,
    config_path: Path,
    judge_model: Any,
    judge_model_id: str,
    max_retries: int,
    timeout_seconds: int,
) -> None:
    with source_path.open("r", encoding="utf-8") as file:
        examples = json.load(file)
    if not isinstance(examples, list):
        raise ValueError(f"Expected a JSON list in result file: {source_path}")
    ground_truth_examples = load_ground_truth_examples(case.dataset.input_path, REPO_ROOT)

    rows: list[dict[str, Any]] = []
    scores: list[int] = []
    judge_errors = 0
    for index, example in enumerate(tqdm(examples, desc=source_path.stem), start=1):
        from_template = get_from_template(example, ground_truth_examples, index - 1)
        if not isinstance(example, dict):
            result = {
                "score": None,
                "explanation": None,
                "judge_error": "Example is not a JSON object",
            }
            question = None
            expected_answer = None
            predicted_answer = None
            predicted_code = None
        else:
            question = example.get("question")
            expected_answer = example.get("expected_answer", example.get("answer"))
            predicted_answer = example.get("predicted_answer")
            predicted_code = example.get("predicted_code")
            metric_result = await llm_answer_judge_result(
                judge_model=judge_model,
                question=question,
                expected_answer=expected_answer,
                predicted_answer=predicted_answer,
                predicted_code=predicted_code,
                max_retries=max_retries,
                timeout_seconds=timeout_seconds,
            )
            result = metric_result.to_dict()

        score = result["score"]
        if score is None:
            judge_errors += 1
        else:
            scores.append(int(score))

        rows.append(
            {
                "example_index": index,
                "question": question,
                "from_template": from_template,
                "expected_answer": expected_answer,
                "predicted_answer": predicted_answer,
                "predicted_code": predicted_code,
                "llm_judge_score": score,
                "llm_judge_explanation": result["explanation"],
                "judge_error": result["judge_error"],
            }
        )

    mean_score = sum(scores) / len(scores) if scores else None
    payload = {
        "metric": "llm_answer_judge",
        "metric_version": 1,
        "calculated_at": datetime.now(timezone.utc).isoformat(),
        "experiment_result_id": source_path.stem,
        "source_result_path": relative_path_text(source_path),
        "config_path": relative_path_text(config_path),
        "dataset": case.dataset.name,
        "graph": case.graph.name,
        "workflow": case.workflow,
        "llm_model": case.llm_model,
        "judge_model": judge_model_id,
        "num_examples": len(rows),
        "num_judged": len(scores),
        "num_judge_errors": judge_errors,
        "mean_llm_judge_score": mean_score,
        "llm_judge_accuracy_percent": mean_score * 100 if mean_score is not None else None,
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


def print_dry_run(
    jobs: list[tuple[ExperimentCase, Path, Path]],
    *,
    judge_model: str,
) -> None:
    if not jobs:
        print("Dry run: no pending result files found.")
        return
    print(f"Dry run: pending LLM-answer-judge metric jobs using {judge_model}:")
    for case, source_path, output_path in jobs:
        print(f"- {case.label()}")
        print(f"  input:  {source_path}")
        print(f"  output: {output_path}")


if __name__ == "__main__":
    main()
