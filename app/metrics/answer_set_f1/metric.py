"""Answer-set Precision/Recall/F1 for structured query answers.

This metric adapts the SQuAD-style precision/recall/F1 idea to structured
denotations: parse expected and predicted answer tables, canonicalize answer
values, expand list-valued cells into atomic values, and compare the resulting
answer sets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Any

from ..answer_denotation.metric import (
    coerce_rows,
    extract_execution_error,
    f1_score,
    normalize_value,
    parse_answer,
)


@dataclass(frozen=True)
class AnswerSetF1Result:
    """Detailed answer-set comparison for one example."""

    answer_set_precision_norm: float
    answer_set_recall_norm: float
    answer_set_f1_norm: float
    expected_error: str | None = None
    predicted_error: str | None = None
    expected_value_count: int | None = None
    predicted_value_count: int | None = None
    matched_value_count: int | None = None

    @property
    def score(self) -> float:
        """Primary score used by callers that expect a single metric score."""
        return self.answer_set_f1_norm

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["score"] = self.score
        return payload


def answer_set_f1_norm(expected_answer: Any, predicted_answer: Any) -> float:
    """Return SQuAD-style answer-set F1 over canonicalized answer values."""
    return answer_set_f1_result(
        expected_answer=expected_answer,
        predicted_answer=predicted_answer,
    ).answer_set_f1_norm


def answer_set_f1_result(
    expected_answer: Any,
    predicted_answer: Any,
) -> AnswerSetF1Result:
    """Compute answer-set precision, recall, and F1."""
    try:
        expected_values = answer_value_set(expected_answer)
    except ValueError as exc:
        return AnswerSetF1Result(
            answer_set_precision_norm=0.0,
            answer_set_recall_norm=0.0,
            answer_set_f1_norm=0.0,
            expected_error=str(exc),
        )

    predicted_execution_error = extract_execution_error(predicted_answer)
    if predicted_execution_error is not None:
        return AnswerSetF1Result(
            answer_set_precision_norm=0.0,
            answer_set_recall_norm=0.0,
            answer_set_f1_norm=0.0,
            predicted_error=predicted_execution_error,
            expected_value_count=len(expected_values),
            predicted_value_count=0,
            matched_value_count=0,
        )

    try:
        predicted_values = answer_value_set(predicted_answer)
    except ValueError as exc:
        return AnswerSetF1Result(
            answer_set_precision_norm=0.0,
            answer_set_recall_norm=0.0,
            answer_set_f1_norm=0.0,
            predicted_error=str(exc),
            expected_value_count=len(expected_values),
        )

    matched_count = count_matched_values(expected_values, predicted_values)
    precision = safe_divide(matched_count, len(predicted_values))
    recall = safe_divide(matched_count, len(expected_values))
    return AnswerSetF1Result(
        answer_set_precision_norm=precision,
        answer_set_recall_norm=recall,
        answer_set_f1_norm=f1_score(
            expected_count=len(expected_values),
            predicted_count=len(predicted_values),
            matched_count=matched_count,
        ),
        expected_value_count=len(expected_values),
        predicted_value_count=len(predicted_values),
        matched_value_count=matched_count,
    )


def answer_value_set(answer: Any) -> list[Any]:
    """Return unique normalized atomic answer values from a structured answer."""
    parsed = parse_answer(answer)
    rows = coerce_rows(parsed)
    values: list[Any] = []
    seen: set[Any] = set()
    for row in rows:
        for cell in row:
            for value in flatten_answer_cell(cell):
                append_unique(values, seen, normalize_value(value))
    return values


def flatten_answer_cell(value: Any) -> list[Any]:
    """Expand arrays/lists in an answer cell while preserving scalar atoms."""
    if (
        isinstance(value, (str, bytes, bool, int, float, datetime, date))
        or value is None
    ):
        return [value]
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple, set)):
        flattened: list[Any] = []
        for item in value:
            flattened.extend(flatten_answer_cell(item))
        return flattened
    return [value]


def count_matched_values(
    expected_values: list[Any], predicted_values: list[Any]
) -> int:
    """Count exact canonical answer-set matches."""
    return len(set(expected_values) & set(predicted_values))


def append_unique(values: list[Any], seen: set[Any], candidate: Any) -> None:
    if candidate not in seen:
        seen.add(candidate)
        values.append(candidate)


def safe_divide(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 1.0 if numerator == 0 else 0.0
    return numerator / denominator
