"""Error taxonomy helpers for CypherBench error analysis."""

from __future__ import annotations

import re

ERROR_CATEGORIES = (
    "Syntax Error",
    "Wrong Ent/Rel/Property type",
    "Reversed Direction",
    "Entity Linking",
    "Schema Violation",
    "Pattern Not Aligned with Question",
    "Incorrect Grouping",
    "Incorrect Filtering",
    "Results Not Aligned with Question",
    "Incorrect Deduplication",
)

AUTO_LABELS = (
    "Syntax Error",
    "Reversed Direction",
    "Schema Violation",
    "Incorrect Deduplication",
)


def canonical_label(label: str) -> str | None:
    """Return the canonical taxonomy label for a user/LLM-supplied label."""
    normalized = re.sub(r"\s+", " ", label.strip().lower())
    for category in ERROR_CATEGORIES:
        if normalized == category.lower():
            return category
    aliases = {
        "wrong entity/relation/property type": "Wrong Ent/Rel/Property type",
        "wrong ent rel property type": "Wrong Ent/Rel/Property type",
        "wrong ent/rel/property": "Wrong Ent/Rel/Property type",
        "pattern not aligned": "Pattern Not Aligned with Question",
        "pattern not aligned with question": "Pattern Not Aligned with Question",
        "result not aligned with question": "Results Not Aligned with Question",
        "results not aligned": "Results Not Aligned with Question",
    }
    return aliases.get(normalized)


def parse_labels(raw_labels: str) -> set[str]:
    """Parse semicolon/comma-separated labels and validate against taxonomy."""
    labels: set[str] = set()
    for raw_label in re.split(r"[;,]", raw_labels):
        label = raw_label.strip()
        if not label:
            continue
        canonical = canonical_label(label)
        if canonical is None:
            raise ValueError(
                f"Unknown error label '{label}'. Valid labels: {ERROR_CATEGORIES}"
            )
        labels.add(canonical)
    return labels


def sort_labels(labels: set[str] | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Sort labels in the published taxonomy order."""
    known = [label for label in ERROR_CATEGORIES if label in labels]
    unknown = sorted(set(labels) - set(ERROR_CATEGORIES))
    return tuple(known + unknown)
