"""Convert IFCBench CSV ground truth into the experiment JSON format.

Example:
  uv run python app/benchmarks/ifcbench_csv_to_json.py \
    --input data/benchmarks/IFCBench/ifc-bench-v2.csv \
    --project ac20 \
    --output data/benchmarks/IFCBench/ac20/ifcbench_ac20.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = REPO_ROOT / "data/benchmarks/IFCBench/ifc-bench-v2.csv"
REQUIRED_COLUMNS = ("question", "ground_truth", "ifc_model", "project", "category")


def main() -> None:
    args = parse_args()
    input_path = resolve_repo_path(args.input)
    output_path = resolve_output_path(args.output, project=args.project)
    records = convert_ifcbench_csv(
        input_path,
        project=args.project,
        ifc_model=args.ifc_model,
        categories=args.category,
        limit=args.limit,
    )
    if not records:
        raise SystemExit("No IFCBench rows matched the provided filters.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(records)} IFCBench records: {relative_path_text(output_path)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert IFCBench CSV rows into benchmark JSON records."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_PATH.relative_to(REPO_ROOT)),
        help="Path to ifc-bench-v2.csv. Defaults to data/benchmarks/IFCBench/ifc-bench-v2.csv.",
    )
    parser.add_argument(
        "--output",
        help=(
            "Output JSON path. Defaults to "
            "data/benchmarks/IFCBench/<project>/ifcbench_<project>.json when "
            "--project is set, otherwise data/benchmarks/IFCBench/ifcbench.json."
        ),
    )
    parser.add_argument(
        "--project",
        help="Keep only rows for this IFCBench project, e.g. ac20.",
    )
    parser.add_argument(
        "--ifc-model",
        help="Keep only rows for this IFC model type, e.g. arc.",
    )
    parser.add_argument(
        "--category",
        action="append",
        help="Keep only this IFCBench category. May be repeated.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit converted rows after filtering, useful for smoke tests.",
    )
    return parser.parse_args()


def convert_ifcbench_csv(
    path: Path,
    *,
    project: str | None = None,
    ifc_model: str | None = None,
    categories: list[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Return experiment-ready JSON records from an IFCBench CSV file."""
    selected_categories = {str(category) for category in categories or []}
    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        validate_columns(reader.fieldnames, path)
        for source_row_number, row in enumerate(reader, start=2):
            normalized = normalize_row(row)
            if project is not None and normalized["project"] != project:
                continue
            if ifc_model is not None and normalized["ifc_model"] != ifc_model:
                continue
            if selected_categories and normalized["category"] not in selected_categories:
                continue

            records.append(
                benchmark_record(
                    normalized,
                    source_row_number=source_row_number,
                    output_index=len(records) + 1,
                )
            )
            if limit is not None and len(records) >= limit:
                break

    return records


def validate_columns(fieldnames: list[str] | None, path: Path) -> None:
    if fieldnames is None:
        raise ValueError(f"CSV has no header row: {path}")
    missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
    if missing:
        raise ValueError(
            f"CSV is missing required column(s) {missing}: {path}. "
            f"Found columns: {fieldnames}"
        )


def normalize_row(row: dict[str, str | None]) -> dict[str, str]:
    normalized = {
        key: (row.get(key) or "").strip()
        for key in REQUIRED_COLUMNS
    }
    if not normalized["question"]:
        raise ValueError("IFCBench row has an empty question.")
    if not normalized["ground_truth"]:
        raise ValueError(f"IFCBench row has an empty ground_truth: {normalized['question']}")
    return normalized


def benchmark_record(
    row: dict[str, str],
    *,
    source_row_number: int,
    output_index: int,
) -> dict[str, Any]:
    project_slug = slugify(row["project"] or "unknown_project")
    return {
        "qid": f"ifcbench-{project_slug}-{output_index:04d}",
        "graph": row["project"],
        "question": row["question"],
        "answer": row["ground_truth"],
        "answer_kind": "free_text",
        "from_template": {
            "match_category": f"ifcbench_category_{row['category']}",
            "return_pattern_id": "ifcbench_free_text_ground_truth",
            "ifc_model": row["ifc_model"],
            "project": row["project"],
            "source_row_number": source_row_number,
        },
    }


def resolve_repo_path(path: str | Path) -> Path:
    resolved = Path(path)
    if resolved.is_absolute():
        return resolved
    return REPO_ROOT / resolved


def resolve_output_path(raw_output: str | None, *, project: str | None) -> Path:
    if raw_output:
        return resolve_repo_path(raw_output)
    if project:
        project_slug = slugify(project)
        return REPO_ROOT / "data/benchmarks/IFCBench" / project_slug / f"ifcbench_{project_slug}.json"
    return REPO_ROOT / "data/benchmarks/IFCBench/ifcbench.json"


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip().lower())
    return slug.strip("_") or "unknown"


def relative_path_text(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    main()

