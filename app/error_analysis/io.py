"""Readers for experiment result files, metric sidecars, and annotations."""

from __future__ import annotations

import csv
import glob
import json
from pathlib import Path
import re
from typing import Any

from error_analysis.models import ManualAnnotation, as_optional_str
from error_analysis.taxonomy import parse_labels

KNOWN_METRIC_SUFFIXES = (
    "_execution_accuracy",
    "_executable",
    "_provenance_subgraph_jaccard_similarity",
    "_answer_denotation",
    "_answer_set_f1",
    "_llm_answer_judge",
)


def discover_result_paths(inputs: list[str]) -> list[Path]:
    paths: set[Path] = set()
    for raw_input in inputs:
        expanded = [Path(path) for path in glob.glob(raw_input)]
        candidates = expanded or [Path(raw_input)]
        for candidate in candidates:
            if candidate.is_dir():
                paths.update(candidate.rglob("*.json"))
            elif candidate.is_file():
                paths.add(candidate)
    return sorted(path for path in paths if is_raw_result_file(path))


def is_raw_result_file(path: Path) -> bool:
    if not path.is_file() or path.suffix != ".json":
        return False
    if (
        path.stem.startswith("error_analysis_")
        or path.stem == "error_distribution_report"
    ):
        return False
    if any(part == "error_analysis" for part in path.parts):
        return False
    if any(part == "metric_plots" for part in path.parts):
        return False
    if any(part == "_abort_markers" for part in path.parts):
        return False
    return not path.stem.endswith(KNOWN_METRIC_SUFFIXES)


def load_sidecars(result_path: Path) -> dict[str, dict[str, Any]]:
    sidecars: dict[str, dict[str, Any]] = {}
    for suffix in KNOWN_METRIC_SUFFIXES:
        metric_name = suffix.removeprefix("_")
        sidecar_path = result_path.with_name(f"{result_path.stem}{suffix}.json")
        if not sidecar_path.exists():
            continue
        with sidecar_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if isinstance(payload, dict):
            sidecars[metric_name] = payload
    return sidecars


def result_metadata(
    result_path: Path,
    sidecars: dict[str, dict[str, Any]],
) -> dict[str, str | None]:
    metadata_source = next(iter(sidecars.values()), {})
    parsed = parse_filename_metadata(result_path)
    return {
        "experiment_result_id": str(
            metadata_source.get("experiment_result_id") or result_path.stem
        ),
        "source_result_path": relative_path_text(result_path),
        "dataset": as_optional_str(metadata_source.get("dataset")),
        "graph": as_optional_str(metadata_source.get("graph") or parsed.get("graph")),
        "workflow": as_optional_str(
            metadata_source.get("workflow") or parsed.get("workflow")
        ),
        "llm_model": as_optional_str(
            metadata_source.get("llm_model") or parsed.get("llm_model")
        ),
    }


def parse_filename_metadata(path: Path) -> dict[str, str]:
    stem = path.stem
    graph = path.parent.name
    workflow = ""
    llm_model = ""
    for known_workflow in (
        "single_llm",
        "veri_cypher",
        "veri_cypher_no_entity_check",
    ):
        marker = f"_answers_{known_workflow}_"
        if marker in stem:
            workflow = known_workflow
            llm_model = re.sub(
                r"_\d{8}_\d{6}$",
                "",
                stem.split(marker, maxsplit=1)[1],
            )
            break
    if not workflow:
        match = re.match(
            rf"^{re.escape(graph)}(?:_limit\d+)?_answers_(?P<workflow>.+?)_"
            r"(?P<llm>.+?)_\d{8}_\d{6}$",
            stem,
        )
        if match:
            workflow = match.group("workflow")
            llm_model = match.group("llm")
    return {"graph": graph, "workflow": workflow, "llm_model": llm_model}


def load_result_examples(result_path: Path) -> list[dict[str, Any]]:
    with result_path.open("r", encoding="utf-8") as file:
        examples = json.load(file)
    if not isinstance(examples, list):
        raise ValueError(f"Expected raw result list in {result_path}")
    return [example if isinstance(example, dict) else {} for example in examples]


def rows_by_example_index(raw_rows: Any) -> dict[int, dict[str, Any]]:
    if not isinstance(raw_rows, list):
        return {}
    rows: dict[int, dict[str, Any]] = {}
    for offset, row in enumerate(raw_rows, start=1):
        if not isinstance(row, dict):
            continue
        example_index = row.get("example_index", offset)
        if isinstance(example_index, int):
            rows[example_index] = row
    return rows


def load_manual_annotations(
    path: Path | None,
) -> dict[tuple[str, int], ManualAnnotation]:
    if path is None:
        return {}
    annotations: dict[tuple[str, int], ManualAnnotation] = {}
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            experiment_result_id = row.get("experiment_result_id", "").strip()
            example_index_raw = row.get("example_index", "").strip()
            if not experiment_result_id or not example_index_raw:
                continue
            manual_labels = parse_labels(row.get("manual_labels", ""))
            if not manual_labels:
                continue
            annotations[(experiment_result_id, int(example_index_raw))] = (
                ManualAnnotation(labels=manual_labels, notes=row.get("notes", ""))
            )
    return annotations


def relative_path_text(path: Path) -> str:
    repo_root = Path(__file__).resolve().parents[2]
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return str(path)
