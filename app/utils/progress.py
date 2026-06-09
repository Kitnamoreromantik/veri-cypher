"""Small JSON progress sidecar used by the parallel experiment launcher."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROGRESS_PATH_ENV = "EXPERIMENT_PROGRESS_PATH"


def update_progress(**fields: Any) -> None:
    """Merge fields into the configured progress JSON file, if enabled."""
    raw_path = os.getenv(PROGRESS_PATH_ENV)
    if not raw_path:
        return

    path = Path(raw_path)
    current = _read_progress(path)
    now = time.time()
    if "started_at" not in current:
        current["started_at"] = now

    current.update(fields)
    current["updated_at"] = now
    current["updated_at_text"] = datetime.fromtimestamp(
        now, tz=timezone.utc
    ).isoformat()

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(f"{path.suffix}.tmp")
    temp_path.write_text(
        json.dumps(current, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temp_path, path)


def _read_progress(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}
