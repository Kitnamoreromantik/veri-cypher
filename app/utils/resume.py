"""Resume helpers for partially completed experiment result files."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

KNOWN_RESULT_SIDECAR_SUFFIXES = (
    "_execution_accuracy",
    "_executable",
    "_provenance_subgraph_jaccard_similarity",
    "_answer_denotation",
    "_answer_set_f1",
)


@dataclass(frozen=True)
class ResumeState:
    """Resolved output path and any already completed rows."""

    output_path: Path
    rows: list[dict[str, Any]]
    resumed_from: Path | None


def resolve_resume_state(
    output_template: str | Path,
    qa_data: list[dict[str, Any]],
    *,
    resume: bool,
) -> ResumeState:
    """Return the output file to write, optionally resuming latest valid rows."""
    template = Path(output_template)
    if resume:
        found = find_latest_resume_file(template, qa_data)
        if found is not None:
            path, rows = found
            return ResumeState(output_path=path, rows=rows, resumed_from=path)

    return ResumeState(
        output_path=timestamped_output_path(template),
        rows=[],
        resumed_from=None,
    )


def find_latest_resume_file(
    output_template: Path,
    qa_data: list[dict[str, Any]],
) -> tuple[Path, list[dict[str, Any]]] | None:
    """Find the newest result file whose rows match the benchmark prefix."""
    result_dir = output_template.parent
    if not result_dir.is_dir():
        return None

    pattern = f"{output_template.stem}_*{output_template.suffix or '.json'}"
    candidates = sorted(
        (
            path
            for path in result_dir.glob(pattern)
            if is_resume_candidate(path)
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        rows = load_valid_prefix_rows(candidate, qa_data)
        if rows is not None:
            return candidate, rows
    return None


def timestamped_output_path(output_template: Path) -> Path:
    """Build a new timestamped output path from the timestamp-free template."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = output_template.suffix or ".json"
    base = output_template.with_suffix("") if output_template.suffix else output_template
    return base.with_name(f"{base.name}_{timestamp}{suffix}")


def is_resume_candidate(path: Path) -> bool:
    """Return whether a path can be considered a raw experiment result file."""
    if not path.is_file() or path.suffix != ".json":
        return False
    if path.stem.startswith("ABORTED_"):
        return False
    if any(part == "_abort_markers" for part in path.parts):
        return False
    return not path.stem.endswith(KNOWN_RESULT_SIDECAR_SUFFIXES)


def load_valid_prefix_rows(
    path: Path,
    qa_data: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Load result rows if they exactly match the benchmark question prefix."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(payload, list) or len(payload) > len(qa_data):
        return None

    rows: list[dict[str, Any]] = []
    for index, row in enumerate(payload):
        if not isinstance(row, dict):
            return None
        if row.get("question") != qa_data[index].get("question"):
            return None
        rows.append(row)
    return rows
