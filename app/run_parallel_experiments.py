"""Launch multiple experiment YAML shards in parallel.

Example:
    uv run python app/run_parallel_experiments.py
    uv run python app/run_parallel_experiments.py --dry-run
    uv run python app/monitor_parallel_progress.py logs/parallel_experiments_20260607_123000
    uv run python app/run_parallel_experiments.py -- --only-workflow single_llm
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from rich import print
from rich.console import Console
from monitor_parallel_progress import render_monitor_text
from utils.progress import PROGRESS_PATH_ENV

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_DIR = (
    REPO_ROOT / "configs/experiments/parallel/cypherbench_sweep"
)
EXPERIMENT_RUNNER = REPO_ROOT / "app/run_experiments.py"
EXPERIMENT_LOG_DIR_ENV = "EXPERIMENT_LOG_DIR"
EXPERIMENT_LOG_PREFIX_ENV = "EXPERIMENT_LOG_PREFIX"
DEFAULT_PROGRESS_INTERVAL_SECONDS = 10
DEFAULT_PROGRESS_MODE = "none"
console = Console()


@dataclass
class RunningShard:
    """Track a started experiment shard process and its log sink."""

    config_path: Path
    process: subprocess.Popen[str]
    shard_dir: Path
    progress_path: Path


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run experiment config shards as parallel processes."
    )
    parser.add_argument(
        "--config-dir",
        default=str(DEFAULT_CONFIG_DIR.relative_to(REPO_ROOT)),
        help="Directory containing shard YAML files. Default: %(default)s",
    )
    parser.add_argument(
        "--config",
        action="append",
        dest="config_paths",
        help="Shard YAML file to run. Can be passed multiple times.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only dry-run each shard config; do not start experiment processes.",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Start shards without first dry-running each expanded plan.",
    )
    parser.add_argument(
        "--log-dir",
        default="logs/parallel_experiments",
        help=(
            "Base directory name for dated per-run logs and text outputs. "
            "Default: %(default)s"
        ),
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=DEFAULT_PROGRESS_INTERVAL_SECONDS,
        help=(
            "Seconds between inline progress refreshes when --progress-mode is "
            "snapshot. Use 0 to disable inline progress. "
            "Default: %(default)s"
        ),
    )
    parser.add_argument(
        "--progress-mode",
        choices=("none", "snapshot"),
        default=DEFAULT_PROGRESS_MODE,
        help=(
            "Inline progress display mode. 'none' prints only launcher messages "
            "and is best paired with app/monitor_parallel_progress.py in a "
            "second terminal. 'snapshot' appends compact tqdm-style snapshots. "
            "Default: %(default)s"
        ),
    )
    args, runner_args = parser.parse_known_args()
    if runner_args and runner_args[0] == "--":
        runner_args = runner_args[1:]
    return args, runner_args


def main() -> None:
    args, runner_args = parse_args()
    config_paths = discover_config_paths(args)

    if not args.skip_preflight or args.dry_run:
        dry_run_shards(config_paths, runner_args)

    if args.dry_run:
        return

    run_log_dir = dated_log_dir(resolve_repo_path(args.log_dir))
    shards = start_shards(config_paths, runner_args, run_log_dir)
    print_monitor_hint(run_log_dir)
    try:
        wait_for_shards(
            shards,
            progress_interval=args.progress_interval,
            progress_mode=args.progress_mode,
        )
    except KeyboardInterrupt:
        terminate_shards(shards)
        raise


def discover_config_paths(args: argparse.Namespace) -> list[Path]:
    if args.config_paths:
        paths = [resolve_repo_path(path) for path in args.config_paths]
    else:
        config_dir = resolve_repo_path(args.config_dir)
        paths = sorted(config_dir.glob("*.yaml"))

    if not paths:
        raise SystemExit("No shard YAML configs found.")

    missing = [path for path in paths if not path.is_file()]
    if missing:
        details = "\n".join(f"- {path}" for path in missing)
        raise SystemExit(f"Shard config file not found:\n{details}")

    return paths


def dry_run_shards(config_paths: list[Path], runner_args: list[str]) -> None:
    print(f"Dry-running {len(config_paths)} experiment shard config(s)...")
    for config_path in config_paths:
        print(f"\n[bold]Shard dry-run:[/bold] {relative(config_path)}")
        result = subprocess.run(
            runner_command(config_path, runner_args, dry_run=True),
            cwd=REPO_ROOT,
            check=False,
            text=True,
        )
        if result.returncode != 0:
            raise SystemExit(
                f"Dry-run failed for {relative(config_path)} "
                f"with exit code {result.returncode}."
            )


def start_shards(
    config_paths: list[Path],
    runner_args: list[str],
    log_dir: Path,
) -> list[RunningShard]:
    log_dir.mkdir(parents=True, exist_ok=True)
    shards: list[RunningShard] = []
    print(f"\nStarting {len(config_paths)} experiment shard process(es)...")
    print(f"Experiment log/output folder: {relative(log_dir)}")

    for config_path in config_paths:
        shard_dir = log_dir / config_path.stem
        shard_dir.mkdir(parents=True, exist_ok=True)
        progress_path = shard_dir / "progress.json"
        process = subprocess.Popen(
            runner_command(config_path, runner_args),
            cwd=REPO_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=shard_env(shard_dir, config_path.stem, progress_path),
            text=True,
        )
        shards.append(
            RunningShard(
                config_path=config_path,
                process=process,
                shard_dir=shard_dir,
                progress_path=progress_path,
            )
        )
        print(
            f"Started {relative(config_path)} as pid {process.pid}; "
            f"logs: {relative(shard_dir)}; progress: {relative(progress_path)}"
        )

    return shards


def print_monitor_hint(log_dir: Path) -> None:
    print(
        "Progress monitor command: "
        f"uv run python app/monitor_parallel_progress.py {relative(log_dir)}"
    )


def wait_for_shards(
    shards: list[RunningShard],
    *,
    progress_interval: int,
    progress_mode: str,
) -> None:
    pending = set(range(len(shards)))
    failed: list[tuple[RunningShard, int]] = []
    next_progress_at = time.monotonic()
    inline_progress = progress_interval > 0 and progress_mode != "none"

    try:
        while pending:
            if inline_progress and time.monotonic() >= next_progress_at:
                update_progress_display(shards, progress_mode)
                next_progress_at = time.monotonic() + progress_interval

            for index in list(pending):
                shard = shards[index]
                returncode = shard.process.poll()
                if returncode is None:
                    continue

                pending.remove(index)
                update_progress_display(shards, progress_mode)
                if returncode == 0:
                    console.print(f"Finished {relative(shard.config_path)}")
                    continue

                failed.append((shard, returncode))
                console.print(
                    f"[red]Failed[/red] {relative(shard.config_path)} "
                    f"with exit code {returncode}; logs: {failure_log_hint(shard)}"
                )

            if pending:
                time.sleep(1)
    finally:
        if inline_progress:
            update_progress_display(shards, progress_mode)

    if failed:
        console.print("\n[red]One or more shard processes failed:[/red]")
        for shard, returncode in failed:
            console.print(
                f"- {relative(shard.config_path)} exited {returncode}; "
                f"logs: {failure_log_hint(shard)}"
            )
        raise SystemExit(1)


def terminate_shards(shards: list[RunningShard]) -> None:
    if not shards:
        return
    print("\nStopping running shard processes...")
    for shard in shards:
        if shard.process.poll() is None:
            shard.process.terminate()
    for shard in shards:
        if shard.process.poll() is None:
            shard.process.wait(timeout=15)


def dated_log_dir(base_log_dir: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return base_log_dir.with_name(f"{base_log_dir.name}_{timestamp}")


def shard_env(log_dir: Path, shard_name: str, progress_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env[EXPERIMENT_LOG_DIR_ENV] = str(log_dir)
    env[EXPERIMENT_LOG_PREFIX_ENV] = shard_name
    env[PROGRESS_PATH_ENV] = str(progress_path)
    return env


def failure_log_hint(shard: RunningShard) -> str:
    progress = read_progress(shard.progress_path)
    case_log_dir = progress.get("case_log_dir")
    if isinstance(case_log_dir, str) and case_log_dir:
        return relative(Path(case_log_dir))
    return relative(shard.shard_dir)


def update_progress_display(
    shards: list[RunningShard],
    progress_mode: str,
) -> None:
    if progress_mode == "snapshot" and shards:
        console.print(render_monitor_text(shards[0].shard_dir.parent))


def read_progress(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def runner_command(
    config_path: Path,
    runner_args: list[str],
    *,
    dry_run: bool = False,
) -> list[str]:
    command = [
        sys.executable,
        str(EXPERIMENT_RUNNER),
        "--config",
        str(config_path),
    ]
    command.extend(runner_args)
    if dry_run:
        command.append("--dry-run")
    return command


def resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return REPO_ROOT / candidate


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    main()
