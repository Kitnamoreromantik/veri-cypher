"""Shared helpers for metric runner result enrichment."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any


def load_ground_truth_examples(input_path: str | Path, repo_root: Path) -> list[Any]:
    """Load benchmark examples used to create an experiment result file."""
    path = Path(input_path)
    if not path.is_absolute():
        path = repo_root / path

    with path.open("r", encoding="utf-8") as file:
        examples = json.load(file)
    if not isinstance(examples, list):
        raise ValueError(f"Expected a JSON list in ground-truth file: {path}")
    return examples


def get_from_template(
    example: Any,
    ground_truth_examples: list[Any],
    zero_based_index: int,
) -> Any:
    """Return template metadata from a result row or its ground-truth source row."""
    if isinstance(example, dict):
        from_template = example.get("from_template")
        if from_template is not None:
            return deepcopy(from_template)

    if 0 <= zero_based_index < len(ground_truth_examples):
        ground_truth_example = ground_truth_examples[zero_based_index]
        if isinstance(ground_truth_example, dict):
            from_template = ground_truth_example.get("from_template")
            if from_template is not None:
                return deepcopy(from_template)

    return None
