"""Watch parallel experiment progress sidecars in a separate terminal.

Example:
    uv run python app/monitor_parallel_progress.py logs/parallel_experiments_20260607_123000
    uv run python app/monitor_parallel_progress.py --latest
    uv run python app/monitor_parallel_progress.py --once logs/parallel_experiments_20260607_123000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_BASE = REPO_ROOT / "logs/parallel_experiments"
DEFAULT_INTERVAL_SECONDS = 2


@dataclass(frozen=True)
class ProgressRow:
    shard: str
    state: str
    elapsed: str
    case: str
    question: str
    phase: str
    experiment: str
    updated: str
    case_index: int | None
    total_cases: int | None
    completed_cases: int | None
    question_index: int | None
    total_questions: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render progress.json files for a parallel experiment run."
    )
    parser.add_argument(
        "log_dir",
        nargs="?",
        help=(
            "Dated parallel experiment log directory, for example "
            "logs/parallel_experiments_20260607_123000. If omitted, the newest "
            "logs/parallel_experiments_* directory is used."
        ),
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Watch the newest logs/parallel_experiments_* directory.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_INTERVAL_SECONDS,
        help="Seconds between refreshes. Default: %(default)s",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Print one snapshot and exit.",
    )
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="Append text snapshots instead of repainting the terminal.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_dir = resolve_log_dir(args.log_dir, latest=args.latest)

    if args.once:
        print(render_monitor_text(log_dir))
        return

    if args.no_clear:
        watch_text_snapshots(log_dir, interval=args.interval)
        return

    watch_repainted_text(log_dir, interval=args.interval)


def watch_repainted_text(log_dir: Path, *, interval: float) -> None:
    rendered_lines = 0
    hide_cursor = sys.stdout.isatty()
    if hide_cursor:
        sys.stdout.write("\x1b[?25l")
        sys.stdout.flush()
    try:
        while True:
            rendered_lines = repaint_text(
                render_monitor_text(log_dir),
                previous_lines=rendered_lines,
            )
            time.sleep(max(0.2, interval))
    except KeyboardInterrupt:
        pass
    finally:
        if hide_cursor:
            sys.stdout.write("\x1b[?25h")
            sys.stdout.flush()
        if rendered_lines:
            sys.stdout.write("\n")
            sys.stdout.flush()


def repaint_text(text: str, *, previous_lines: int) -> int:
    normalized = text.rstrip("\n")
    line_count = normalized.count("\n") + 1 if normalized else 0
    if previous_lines:
        sys.stdout.write(f"\x1b[{previous_lines}A")
    sys.stdout.write("\x1b[J")
    sys.stdout.write(normalized)
    if normalized:
        sys.stdout.write("\n")
    sys.stdout.flush()
    return line_count


def watch_text_snapshots(log_dir: Path, *, interval: float) -> None:
    try:
        while True:
            print(render_monitor_text(log_dir), flush=True)
            time.sleep(max(0.2, interval))
    except KeyboardInterrupt:
        pass


def render_monitor_text(log_dir: Path) -> str:
    rows = progress_rows(log_dir)
    lines = [
        f"Parallel experiment progress - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Log folder: {relative(log_dir)}",
        "",
    ]

    if not rows:
        lines.append("Waiting for shard progress.json files...")
        return "\n".join(lines)

    for row in rows:
        lines.extend(format_progress_block(row))
    return "\n".join(lines)


def progress_rows(log_dir: Path) -> list[ProgressRow]:
    progress_paths = sorted(log_dir.glob("*/progress.json"))
    rows: list[ProgressRow] = []
    for progress_path in progress_paths:
        progress = read_progress(progress_path)
        rows.append(
            ProgressRow(
                shard=progress_path.parent.name,
                state=str(progress.get("status") or "starting"),
                elapsed=format_elapsed(progress.get("started_at")),
                case=format_current_of_total(
                    progress.get("case_index"),
                    progress.get("total_cases"),
                ),
                question=format_current_of_total(
                    progress.get("question_index"),
                    progress.get("total_questions"),
                ),
                phase=str(
                    progress.get("phase") or "waiting for first progress update"
                ),
                experiment=compact_run_label(progress),
                updated=format_updated_age(progress.get("updated_at")),
                case_index=optional_int(progress.get("case_index")),
                total_cases=optional_int(progress.get("total_cases")),
                completed_cases=optional_int(progress.get("completed_cases")),
                question_index=optional_int(progress.get("question_index")),
                total_questions=optional_int(progress.get("total_questions")),
            )
        )
    return rows


def format_progress_block(row: ProgressRow) -> list[str]:
    total = row.total_cases or 0
    completed = completed_case_count(row)
    status = row.state.upper() if row.state in {"failed", "aborted"} else row.state
    prefix = f"{row.shard:<8} {status:<9}"
    if total > 0:
        bar = tqdm.format_meter(
            completed,
            total,
            elapsed=0,
            ncols=82,
            prefix=prefix,
            bar_format="{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
        )
    else:
        bar = f"{prefix} waiting for case plan"

    details = " | ".join(
        part
        for part in (
            f"case {row.case}",
            f"question {row.question}" if row.question_index is not None else None,
            row.phase,
            row.experiment or None,
            f"elapsed {row.elapsed}",
            f"updated {row.updated}" if row.updated else None,
        )
        if part
    )
    return [bar, f"  {details}", ""]


def completed_case_count(row: ProgressRow) -> int:
    total = row.total_cases or 0
    if total <= 0:
        return 0
    if row.state == "completed":
        return total
    if row.completed_cases is not None:
        return clamp(row.completed_cases, maximum=total)
    if row.case_index is not None:
        return clamp(row.case_index, maximum=total)
    return 0


def optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def clamp(value: int, *, maximum: int) -> int:
    return max(0, min(value, maximum))


def read_progress(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def compact_run_label(progress: dict[str, Any]) -> str:
    dataset = progress.get("dataset")
    workflow = progress.get("workflow")
    llm_model = progress.get("llm_model")
    parts = [
        str(part)
        for part in (
            dataset,
            workflow,
            short_model(str(llm_model)) if llm_model else None,
        )
        if part
    ]
    return " / ".join(parts)


def short_model(model_id: str) -> str:
    return model_id.split(":", maxsplit=1)[-1]


def format_current_of_total(current: Any, total: Any) -> str:
    if total is None:
        return "-"
    if current is None:
        return f"- of {total}"
    return f"{current} of {total}"


def format_elapsed(started_at: Any) -> str:
    if not isinstance(started_at, (int, float)):
        return "00:00:00"
    return format_duration(max(0, int(time.time() - started_at)))


def format_updated_age(updated_at: Any) -> str:
    if not isinstance(updated_at, (int, float)):
        return ""
    return f"{format_duration(max(0, int(time.time() - updated_at)))} ago"


def format_duration(total_seconds: int) -> str:
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def resolve_log_dir(raw_log_dir: str | None, *, latest: bool) -> Path:
    if latest or raw_log_dir is None:
        return latest_log_dir()

    candidate = Path(raw_log_dir)
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    return candidate


def latest_log_dir() -> Path:
    parent = DEFAULT_LOG_BASE.parent
    pattern = f"{DEFAULT_LOG_BASE.name}_*"
    candidates = sorted(
        (path for path in parent.glob(pattern) if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise SystemExit(f"No log directories found matching {relative(parent / pattern)}")
    return candidates[-1]


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    main()
