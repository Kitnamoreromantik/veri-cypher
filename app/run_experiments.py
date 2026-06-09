"""
uv run python app/run_experiments.py --config configs/experiments/cypherbench_sweep.yaml
uv run python app/run_experiments.py --config configs/experiments/cypherbench_sweep.yaml --dry-run
uv run python app/run_experiments.py --config configs/experiments/cypherbench_sweep.yaml --only-dataset company --only-workflow single_llm --limit 1
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
from datetime import datetime
from pathlib import Path

from rich import print
from tqdm import tqdm

from experiment_config import (
    DEFAULT_CONFIG_PATH,
    expand_experiment_cases,
    load_experiment_config,
)
from main import configure_case_logging, run_benchmark_case
from memgraph_lifecycle import ensure_memgraph_running, load_graph_data
from utils.progress import update_progress

EXPERIMENT_LOG_DIR_ENV = "EXPERIMENT_LOG_DIR"
DEFAULT_RUN_LOG_DIR = (
    Path("logs") / f"experiments_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run benchmark experiment matrices.")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to the experiment YAML config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print expanded experiment cases without running benchmarks.",
    )
    parser.add_argument(
        "--only-dataset",
        action="append",
        dest="only_datasets",
        help="Run only this dataset axis value. Can be passed multiple times.",
    )
    parser.add_argument(
        "--only-graph",
        action="append",
        dest="only_graphs",
        help="Run only this graph axis value. Can be passed multiple times.",
    )
    parser.add_argument(
        "--only-llm",
        action="append",
        dest="only_llms",
        help="Run only this LLM axis value. Can be passed multiple times.",
    )
    parser.add_argument(
        "--only-workflow",
        action="append",
        dest="only_workflows",
        help="Run only this workflow axis value. Can be passed multiple times.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit the number of expanded cases.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume each case from the newest compatible partial result file "
            "instead of starting a new timestamped result."
        ),
    )
    return parser.parse_args()


async def run_experiments() -> None:
    args = parse_args()
    config = load_experiment_config(args.config)
    cases = expand_experiment_cases(
        config,
        only_datasets=args.only_datasets,
        only_graphs=args.only_graphs,
        only_llms=args.only_llms,
        only_workflows=args.only_workflows,
        limit=args.limit,
    )

    if not cases:
        raise SystemExit("No experiment cases matched the config and filters.")

    update_progress(
        status="planned",
        phase="expanded cases",
        config_path=str(Path(args.config)),
        total_cases=len(cases),
        completed_cases=0,
        case_index=0,
        resume=args.resume,
    )

    print(f"Experiment config: {Path(args.config)}")
    print(f"Expanded cases: {len(cases)}")
    for index, case in enumerate(cases, start=1):
        print(f"{index}. {case.label()}")
        print(f"   input:  {case.dataset.input_path}")
        print(f"   graph:  {case.graph.graph_data_path}")
        print(f"   output: {case.output_path}")

    if args.dry_run:
        update_progress(status="dry_run_complete", phase="dry-run complete")
        return

    try:
        update_progress(status="starting", phase="starting Memgraph")
        ensure_memgraph_running(config.runtime.memgraph)
    except (RuntimeError, TimeoutError) as error:
        update_progress(
            status="failed",
            phase="Memgraph startup failed",
            error=str(error),
        )
        print(f"[red]Experiment startup failed:[/red]\n{error}")
        raise SystemExit(1) from error

    loaded_graph_key: tuple[str, str] | None = None
    for case_index, case in enumerate(
        tqdm(cases, desc="Running experiments", position=0),
        start=1,
    ):
        case_log_dir = case_log_directory(case, case_index)
        configure_case_logging(case_log_dir, log_stem=case_log_file_stem(case))
        tqdm.write(f"\nRunning experiment: {case.label()}")
        update_progress(
            status="running",
            phase="case starting",
            case_index=case_index,
            completed_cases=case_index - 1,
            total_cases=len(cases),
            case_label=case.label(),
            dataset=case.dataset.name,
            graph=case.graph.name,
            workflow=case.workflow,
            llm_model=case.llm_model,
            total_questions=None,
            question_index=0,
            completed_questions=0,
            case_log_dir=str(case_log_dir),
        )
        graph_key = (case.graph.name, case.graph.graph_data_path)
        if graph_key != loaded_graph_key:
            try:
                update_progress(
                    status="running",
                    phase=f"loading graph {case.graph.name}",
                )
                load_graph_data(config.runtime.memgraph, case.graph)
            except (FileNotFoundError, RuntimeError) as error:
                update_progress(
                    status="failed",
                    phase="graph loading failed",
                    error=str(error),
                )
                print(f"[red]Graph loading failed:[/red]\n{error}")
                raise SystemExit(1) from error
            loaded_graph_key = graph_key
        await run_benchmark_case(case, resume=args.resume)
        update_progress(
            status="running",
            phase="case complete",
            completed_cases=case_index,
            question_index=None,
            completed_questions=None,
        )

    update_progress(
        status="completed",
        phase="all cases complete",
        completed_cases=len(cases),
        case_index=len(cases),
    )


def case_log_directory(case, case_index: int) -> Path:
    base_dir = Path(os.getenv(EXPERIMENT_LOG_DIR_ENV, str(DEFAULT_RUN_LOG_DIR)))
    folder_name = f"case_{case_index:03d}_{case_log_file_stem(case)}"
    return base_dir / folder_name


def case_log_file_stem(case) -> str:
    return safe_path_part(Path(case.output_path).stem)


def safe_path_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-") or "unknown"


if __name__ == "__main__":
    asyncio.run(run_experiments())
