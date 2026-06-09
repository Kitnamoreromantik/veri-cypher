"""Data models used by error-analysis readers, analyzers, and reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GraphSchema:
    labels: set[str] = field(default_factory=set)
    rel_types: set[str] = field(default_factory=set)
    properties_by_label: dict[str, set[str]] = field(default_factory=dict)
    valid_relationships: set[tuple[str, str, str]] = field(default_factory=set)

    @property
    def all_properties(self) -> set[str]:
        properties: set[str] = set()
        for label_properties in self.properties_by_label.values():
            properties.update(label_properties)
        return properties


@dataclass(frozen=True)
class QueryShape:
    labels: set[str]
    rel_types: set[str]
    properties: set[str]
    string_literals: set[str]
    has_where: bool
    has_distinct: bool
    has_aggregation: bool
    return_text: str
    pattern_signature: tuple[str, ...]


@dataclass(frozen=True)
class ManualAnnotation:
    labels: set[str]
    notes: str = ""


@dataclass(frozen=True)
class ExampleAnalysis:
    experiment_result_id: str
    source_result_path: str
    dataset: str | None
    graph: str | None
    workflow: str | None
    llm_model: str | None
    example_index: int
    question: str | None
    correct: bool
    labels: tuple[str, ...]
    auto_labels: tuple[str, ...]
    candidate_labels: tuple[str, ...]
    manual_labels: tuple[str, ...]
    inspector_labels: tuple[str, ...] = ()
    needs_review: bool = False
    notes: str = ""
    expected_code: str | None = None
    predicted_code: str | None = None
    expected_answer: Any = None
    predicted_answer: Any = None
    pred_error: str | None = None
    answer_exact_match_norm: float | None = None
    provenance_subgraph_jaccard_similarity: float | None = None
    inspector_confidence: str | None = None
    inspector_rationale: dict[str, str] = field(default_factory=dict)
    inspector_error: str | None = None


@dataclass(frozen=True)
class AnalysisReport:
    generated_at: str
    inspector_enabled: bool
    inspector_model: str | None
    summary: list[dict[str, Any]]
    examples: list[dict[str, Any]]
    report_id: str | None = None
    source_paths: list[str] = field(default_factory=list)


def as_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def as_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
