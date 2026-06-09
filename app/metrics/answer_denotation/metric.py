"""Normalized answer-denotation metrics.

The metrics compare expected and predicted answer tables without executing
Cypher. They are intended to complement execution accuracy when the final answer
itself is available as structured data.
"""

from __future__ import annotations

from collections.abc import Iterator
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, datetime
from itertools import permutations
import json
import math
import re
from typing import Any

FLOAT_ABS_TOL = 1e-6
FLOAT_REL_TOL = 1e-9


@dataclass(frozen=True)
class AnswerDenotationResult:
    """Detailed normalized answer comparison for one example."""

    answer_exact_match_norm: float
    answer_cell_f1_norm: float
    answer_row_f1_norm: float
    expected_error: str | None = None
    predicted_error: str | None = None
    expected_row_count: int | None = None
    predicted_row_count: int | None = None
    expected_column_count: int | None = None
    predicted_column_count: int | None = None
    matched_row_count: int | None = None
    matched_cell_count: int | None = None
    order_matters: bool = False

    @property
    def score(self) -> float:
        """Primary score used by callers that expect a single metric score."""
        return self.answer_exact_match_norm

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["score"] = self.score
        return payload


def answer_exact_match_norm(
    expected_answer: Any,
    predicted_answer: Any,
    *,
    expected_code: str | None = None,
) -> float:
    """Return 1.0 when normalized expected and predicted answer tables match."""
    return answer_denotation_result(
        expected_answer=expected_answer,
        predicted_answer=predicted_answer,
        expected_code=expected_code,
    ).answer_exact_match_norm


def answer_cell_f1_norm(
    expected_answer: Any,
    predicted_answer: Any,
    *,
    expected_code: str | None = None,
) -> float:
    """Return cell-level F1 over normalized answer cells."""
    return answer_denotation_result(
        expected_answer=expected_answer,
        predicted_answer=predicted_answer,
        expected_code=expected_code,
    ).answer_cell_f1_norm


def answer_row_f1_norm(
    expected_answer: Any,
    predicted_answer: Any,
    *,
    expected_code: str | None = None,
) -> float:
    """Return row-level F1 over complete normalized answer rows."""
    return answer_denotation_result(
        expected_answer=expected_answer,
        predicted_answer=predicted_answer,
        expected_code=expected_code,
    ).answer_row_f1_norm


def answer_denotation_result(
    expected_answer: Any,
    predicted_answer: Any,
    *,
    expected_code: str | None = None,
) -> AnswerDenotationResult:
    """Compute normalized exact match, cell F1, and row F1."""
    order_matters = bool(expected_code and "order by" in expected_code.lower())

    try:
        expected_table = normalize_answer_table(expected_answer)
    except ValueError as exc:
        return AnswerDenotationResult(
            answer_exact_match_norm=0.0,
            answer_cell_f1_norm=0.0,
            answer_row_f1_norm=0.0,
            expected_error=str(exc),
            order_matters=order_matters,
        )

    try:
        expected_width = table_width(expected_table)
    except ValueError as exc:
        return AnswerDenotationResult(
            answer_exact_match_norm=0.0,
            answer_cell_f1_norm=0.0,
            answer_row_f1_norm=0.0,
            expected_error=str(exc),
            expected_row_count=len(expected_table),
            order_matters=order_matters,
        )

    predicted_execution_error = extract_execution_error(predicted_answer)
    if predicted_execution_error is not None:
        return AnswerDenotationResult(
            answer_exact_match_norm=0.0,
            answer_cell_f1_norm=0.0,
            answer_row_f1_norm=0.0,
            predicted_error=predicted_execution_error,
            expected_row_count=len(expected_table),
            expected_column_count=expected_width,
            order_matters=order_matters,
        )

    try:
        predicted_table = normalize_answer_table(
            predicted_answer,
            expected_width=expected_width,
        )
    except ValueError as exc:
        return AnswerDenotationResult(
            answer_exact_match_norm=0.0,
            answer_cell_f1_norm=0.0,
            answer_row_f1_norm=0.0,
            predicted_error=str(exc),
            expected_row_count=len(expected_table),
            expected_column_count=expected_width,
            order_matters=order_matters,
        )

    try:
        predicted_width = table_width(predicted_table)
        comparison = compare_tables(
            expected_table=expected_table,
            predicted_table=predicted_table,
            order_matters=order_matters,
        )
    except ValueError as exc:
        return AnswerDenotationResult(
            answer_exact_match_norm=0.0,
            answer_cell_f1_norm=0.0,
            answer_row_f1_norm=0.0,
            predicted_error=str(exc),
            expected_row_count=len(expected_table),
            predicted_row_count=len(predicted_table),
            expected_column_count=expected_width,
            order_matters=order_matters,
        )

    return AnswerDenotationResult(
        answer_exact_match_norm=comparison.exact_match,
        answer_cell_f1_norm=comparison.cell_f1,
        answer_row_f1_norm=comparison.row_f1,
        expected_row_count=len(expected_table),
        predicted_row_count=len(predicted_table),
        expected_column_count=expected_width,
        predicted_column_count=predicted_width,
        matched_row_count=comparison.matched_rows,
        matched_cell_count=comparison.matched_cells,
        order_matters=order_matters,
    )


@dataclass(frozen=True)
class TableComparison:
    exact_match: float
    cell_f1: float
    row_f1: float
    matched_rows: int
    matched_cells: int


NormalizedRow = tuple[Any, ...]


def normalize_answer_table(
    answer: Any,
    *,
    expected_width: int | None = None,
) -> list[NormalizedRow]:
    """Parse and normalize an answer into a table represented as row tuples."""
    parsed = parse_answer(answer)
    rows = coerce_rows(parsed, expected_width=expected_width)
    return [tuple(normalize_value(value) for value in row) for row in rows]


def parse_answer(answer: Any) -> Any:
    """Parse JSON strings while accepting already-structured answers."""
    if answer is None:
        raise ValueError("Missing answer")
    if isinstance(answer, str):
        text = _strip_code_fence(answer.strip())
        if not text:
            raise ValueError("Missing answer")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            extracted = _extract_json_payload(text)
            if extracted is None:
                raise ValueError("Answer is not valid JSON")
            try:
                return json.loads(extracted)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Answer is not valid JSON: {exc}") from exc
    return answer


def extract_execution_error(answer: Any) -> str | None:
    """Return executor error text for the exact saved error-answer shapes."""
    parsed = _parse_json_if_string(answer)
    if _is_single_error_dict(parsed):
        return str(parsed["error"])
    if (
        isinstance(parsed, list)
        and len(parsed) == 1
        and _is_single_error_dict(parsed[0])
    ):
        return str(parsed[0]["error"])
    return None


def _parse_json_if_string(answer: Any) -> Any:
    if not isinstance(answer, str):
        return answer
    text = _strip_code_fence(answer.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return answer


def _is_single_error_dict(value: Any) -> bool:
    if not isinstance(value, dict) or set(value) != {"error"} or not value["error"]:
        return False
    error_text = str(value["error"])
    return error_text == "Empty query" or error_text.startswith(
        "Memgraph returned the exception:"
    )


def coerce_rows(
    parsed: Any,
    *,
    expected_width: int | None = None,
) -> list[list[Any]]:
    """Coerce supported answer shapes into list-of-row lists."""
    if isinstance(parsed, dict):
        table_like = _first_table_like_dict_value(parsed)
        if table_like is not None:
            return coerce_rows(table_like, expected_width=expected_width)
        return [[parsed[key] for key in sorted(parsed, key=str)]]

    if not isinstance(parsed, list):
        return [[parsed]]

    if not parsed:
        return []

    if all(isinstance(row, dict) for row in parsed):
        keys = sorted({key for row in parsed for key in row}, key=str)
        return [[row.get(key) for key in keys] for row in parsed]

    if all(isinstance(row, (list, tuple)) for row in parsed):
        return [list(row) for row in parsed]

    if expected_width == 1:
        return [[value] for value in parsed]
    if expected_width is not None and len(parsed) == expected_width:
        return [list(parsed)]
    return [[value] for value in parsed]


def normalize_value(value: Any) -> Any:
    """Normalize a cell value into a hashable, comparison-friendly value."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return ("number", float(value))
    if isinstance(value, float):
        if math.isnan(value):
            return ("nan",)
        if math.isinf(value):
            return ("inf", 1 if value > 0 else -1)
        return ("number", float(value))
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        items = (
            (normalize_value(key), normalize_value(val)) for key, val in value.items()
        )
        return tuple(sorted(items, key=_stable_sort_key))
    if isinstance(value, (list, tuple, set)):
        items = tuple(normalize_value(item) for item in value)
        return tuple(sorted(items, key=_stable_sort_key))
    return str(value).strip()


def compare_tables(
    *,
    expected_table: list[NormalizedRow],
    predicted_table: list[NormalizedRow],
    order_matters: bool,
) -> TableComparison:
    """Compare normalized tables without dropping predicted cells."""
    expected_width = table_width(expected_table)
    predicted_width = table_width(predicted_table)
    expected_cell_count = len(expected_table) * expected_width
    predicted_cell_count = len(predicted_table) * predicted_width
    matched_cells = count_matched_cells(expected_table, predicted_table)
    cell_score = cell_f1(
        expected_count=expected_cell_count,
        predicted_count=predicted_cell_count,
        matched_count=matched_cells,
    )

    if expected_width == 0:
        exact = float(len(expected_table) == len(predicted_table))
        return TableComparison(
            exact_match=exact,
            cell_f1=exact,
            row_f1=exact,
            matched_rows=len(expected_table),
            matched_cells=0,
        )

    if expected_width != predicted_width:
        return TableComparison(
            exact_match=0.0,
            cell_f1=cell_score,
            row_f1=0.0,
            matched_rows=0,
            matched_cells=matched_cells,
        )

    best = TableComparison(
        exact_match=0.0,
        cell_f1=cell_score,
        row_f1=0.0,
        matched_rows=0,
        matched_cells=matched_cells,
    )
    for selection in predicted_column_selections(
        expected_width=expected_width,
        predicted_width=predicted_width,
    ):
        aligned_predicted = [
            tuple(row[index] for index in selection) for row in predicted_table
        ]
        matched_rows = count_matched_rows(expected_table, aligned_predicted)
        exact_match = float(
            rows_exact_match(
                expected_table=expected_table,
                predicted_table=aligned_predicted,
                order_matters=order_matters,
            )
        )
        row_score = row_f1(
            expected_count=len(expected_table),
            predicted_count=len(predicted_table),
            matched_count=matched_rows,
        )
        candidate = TableComparison(
            exact_match=exact_match,
            cell_f1=cell_score,
            row_f1=row_score,
            matched_rows=matched_rows,
            matched_cells=matched_cells,
        )
        if (
            candidate.exact_match,
            candidate.row_f1,
            candidate.matched_rows,
            candidate.matched_cells,
        ) > (
            best.exact_match,
            best.row_f1,
            best.matched_rows,
            best.matched_cells,
        ):
            best = candidate
    return best


def predicted_column_selections(
    *,
    expected_width: int,
    predicted_width: int,
):
    """Yield same-width predicted-column permutations compatible with gold rows."""
    if expected_width == predicted_width:
        return column_permutations(expected_width)
    return permutations(range(predicted_width), expected_width)


def rows_exact_match(
    *,
    expected_table: list[NormalizedRow],
    predicted_table: list[NormalizedRow],
    order_matters: bool,
) -> bool:
    if order_matters:
        return rows_equal_with_tolerance(expected_table, predicted_table)
    return (
        count_matched_rows(expected_table, predicted_table)
        == len(expected_table)
        == len(predicted_table)
    )


def count_matched_rows(
    expected_table: list[NormalizedRow],
    predicted_table: list[NormalizedRow],
) -> int:
    """Count multiset row matches using tolerant cell equality."""
    if _can_match_by_exact_value(expected_table, predicted_table):
        predicted_counts = Counter(predicted_table)
        matched = 0
        for expected_row in expected_table:
            if predicted_counts[expected_row] > 0:
                predicted_counts[expected_row] -= 1
                matched += 1
        return matched

    used_predicted: set[int] = set()
    matched = 0
    for expected_row in expected_table:
        for index, predicted_row in enumerate(predicted_table):
            if index in used_predicted:
                continue
            if row_equal(expected_row, predicted_row):
                used_predicted.add(index)
                matched += 1
                break
    return matched


def count_matched_cells(
    expected_table: list[NormalizedRow],
    predicted_table: list[NormalizedRow],
) -> int:
    """Count multiset cell matches using tolerant cell equality."""
    expected_cells = [cell for row in expected_table for cell in row]
    predicted_cells = [cell for row in predicted_table for cell in row]
    if _can_match_by_exact_value(expected_cells, predicted_cells):
        predicted_counts = Counter(predicted_cells)
        matched = 0
        for expected_cell in expected_cells:
            if predicted_counts[expected_cell] > 0:
                predicted_counts[expected_cell] -= 1
                matched += 1
        return matched

    used_predicted: set[int] = set()
    matched = 0
    for expected_cell in expected_cells:
        for index, predicted_cell in enumerate(predicted_cells):
            if index in used_predicted:
                continue
            if value_equal(expected_cell, predicted_cell):
                used_predicted.add(index)
                matched += 1
                break
    return matched


def rows_equal_with_tolerance(
    expected_table: list[NormalizedRow],
    predicted_table: list[NormalizedRow],
) -> bool:
    if len(expected_table) != len(predicted_table):
        return False
    return all(
        row_equal(expected, predicted)
        for expected, predicted in zip(expected_table, predicted_table)
    )


def row_equal(expected_row: NormalizedRow, predicted_row: NormalizedRow) -> bool:
    if len(expected_row) != len(predicted_row):
        return False
    return all(
        value_equal(expected, predicted)
        for expected, predicted in zip(expected_row, predicted_row)
    )


def value_equal(expected: Any, predicted: Any) -> bool:
    if is_normalized_number(expected) and is_normalized_number(predicted):
        return math.isclose(
            expected[1],
            predicted[1],
            rel_tol=FLOAT_REL_TOL,
            abs_tol=FLOAT_ABS_TOL,
        )
    return expected == predicted


def is_normalized_number(value: Any) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and value[0] == "number"
        and isinstance(value[1], float)
    )


def _can_match_by_exact_value(expected: list[Any], predicted: list[Any]) -> bool:
    """Return True when tolerant numeric matching cannot change exact matches."""
    numeric_values = sorted(
        {
            cell[1]
            for value in expected + predicted
            for cell in _iter_normalized_cells(value)
            if is_normalized_number(cell)
        }
    )
    return not _has_distinct_close_numbers(numeric_values)


def _iter_normalized_cells(value: Any) -> Iterator[Any]:
    if isinstance(value, tuple):
        if is_normalized_number(value):
            yield value
            return
        for item in value:
            yield from _iter_normalized_cells(item)


def _has_distinct_close_numbers(values: list[float]) -> bool:
    for left, right in zip(values, values[1:]):
        if left != right and math.isclose(
            left,
            right,
            rel_tol=FLOAT_REL_TOL,
            abs_tol=FLOAT_ABS_TOL,
        ):
            return True
    return False


def cell_f1(
    *,
    expected_count: int,
    predicted_count: int,
    matched_count: int,
) -> float:
    """Return F1 from cell counts."""
    return f1_score(
        expected_count=expected_count,
        predicted_count=predicted_count,
        matched_count=matched_count,
    )


def row_f1(
    *,
    expected_count: int,
    predicted_count: int,
    matched_count: int,
) -> float:
    """Return F1 from complete-row counts."""
    return f1_score(
        expected_count=expected_count,
        predicted_count=predicted_count,
        matched_count=matched_count,
    )


def f1_score(
    *,
    expected_count: int,
    predicted_count: int,
    matched_count: int,
) -> float:
    if expected_count == 0 and predicted_count == 0:
        return 1.0
    if expected_count == 0 or predicted_count == 0 or matched_count == 0:
        return 0.0
    precision = matched_count / predicted_count
    recall = matched_count / expected_count
    return 2 * precision * recall / (precision + recall)


def table_width(table: list[NormalizedRow]) -> int:
    if not table:
        return 0
    widths = {len(row) for row in table}
    if len(widths) != 1:
        raise ValueError(f"Answer table has inconsistent row widths: {sorted(widths)}")
    return len(table[0])


def column_permutations(width: int):
    if width <= 1:
        return [tuple(range(width))]
    return permutations(range(width))


def _first_table_like_dict_value(parsed: dict[Any, Any]) -> Any | None:
    for key in ("answer", "answers", "result", "results", "data", "rows"):
        value = parsed.get(key)
        if isinstance(value, list):
            return value
    return None


def _strip_code_fence(text: str) -> str:
    if not text.startswith("```"):
        return text
    match = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE
    )
    return match.group(1).strip() if match else text


def _extract_json_payload(text: str) -> str | None:
    starts = [index for index, char in enumerate(text) if char in "[{"]
    for start in starts:
        end = _matching_json_end(text, start)
        if end is not None:
            return text[start : end + 1]
    return None


def _matching_json_end(text: str, start: int) -> int | None:
    opening = text[start]
    closing = "]" if opening == "[" else "}"
    stack = [closing]
    in_string = False
    escape = False
    for index in range(start + 1, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            stack.append("]" if char == "[" else "}")
        elif char in "]}":
            if not stack or char != stack[-1]:
                return None
            stack.pop()
            if not stack:
                return index
    return None


def _stable_sort_key(value: Any) -> str:
    return str(value) + str(type(value))
