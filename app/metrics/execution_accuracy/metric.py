"""
Execution accuracy for generated Cypher queries.

Some comparison logic is adapted from:
https://github.com/megagonlabs/cypherbench
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime
from itertools import product
import random
import time
from typing import Any, Protocol

from gqlalchemy import Memgraph


class QueryRunner(Protocol):
    """Minimal query execution interface used by the metric."""

    def run_query(self, query: str, timeout: int | None = None) -> list[dict[str, Any]]:
        """Execute a Cypher query and return rows as dictionaries."""


@dataclass(frozen=True)
class ExecutionAccuracyResult:
    """Detailed execution-accuracy result for one predicted/gold query pair."""

    score: float
    target_seconds: float | None = None
    pred_seconds: float | None = None
    target_error: str | None = None
    pred_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MemgraphQueryRunner:
    """Query runner backed by the same Memgraph connection style as the app."""

    def __init__(self, host: str, port: int):
        self.db = Memgraph(host=host, port=port)

    def run_query(self, query: str, timeout: int | None = None) -> list[dict[str, Any]]:
        # gqlalchemy does not expose a per-call timeout here; the argument is kept
        # for compatibility with the metric interface.
        del timeout
        return list(self.db.execute_and_fetch(_normalize_query(query)))


def execution_accuracy(
    pred_cypher: str | None,
    target_cypher: str | None,
    query_runner: QueryRunner,
    timeout: int = 120,
) -> float:
    """Return 1.0 when predicted and target Cypher have equivalent results."""
    return execution_accuracy_result(
        pred_cypher=pred_cypher,
        target_cypher=target_cypher,
        query_runner=query_runner,
        timeout=timeout,
    ).score


def execution_accuracy_result(
    pred_cypher: str | None,
    target_cypher: str | None,
    query_runner: QueryRunner,
    timeout: int = 120,
) -> ExecutionAccuracyResult:
    """Detailed execution accuracy for two Cypher queries."""
    if not target_cypher or not str(target_cypher).strip():
        return ExecutionAccuracyResult(score=0.0, target_error="Missing target Cypher")
    if not pred_cypher or not str(pred_cypher).strip():
        return ExecutionAccuracyResult(score=0.0, pred_error="Missing predicted Cypher")

    pred_cypher = _normalize_query(pred_cypher)
    target_cypher = _normalize_query(target_cypher)
    if pred_cypher == target_cypher:
        return ExecutionAccuracyResult(score=1.0, target_seconds=0.0, pred_seconds=0.0)

    t0 = time.time()
    try:
        target_executed = query_runner.run_query(target_cypher, timeout=timeout)
    except Exception as exc:
        return ExecutionAccuracyResult(score=0.0, target_error=str(exc))
    target_seconds = time.time() - t0

    t0 = time.time()
    try:
        pred_executed = query_runner.run_query(pred_cypher, timeout=timeout)
        pred_executed = _hashable_records(pred_executed)
    except TypeError as exc:
        return ExecutionAccuracyResult(
            score=0.0,
            target_seconds=target_seconds,
            pred_error=f"Unhashable predicted result: {exc}",
        )
    except Exception as exc:
        return ExecutionAccuracyResult(
            score=0.0,
            target_seconds=target_seconds,
            pred_error=str(exc),
        )
    pred_seconds = time.time() - t0

    try:
        target_executed = _hashable_records(target_executed)
    except TypeError as exc:
        return ExecutionAccuracyResult(
            score=0.0,
            target_seconds=target_seconds,
            pred_seconds=pred_seconds,
            target_error=f"Unhashable target result: {exc}",
        )

    score = _compare_execution(
        pred_executed=pred_executed,
        target_executed=target_executed,
        order_matters="order by" in target_cypher.lower(),
    )
    return ExecutionAccuracyResult(
        score=score,
        target_seconds=target_seconds,
        pred_seconds=pred_seconds,
    )


def to_hashable(obj: Any, unorder_list: bool = True) -> Any:
    """
    Recursively transform lists, dictionaries, sets, and dates to hashable values.
    """
    if isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, tuple):
        return tuple(to_hashable(item) for item in obj)
    if isinstance(obj, list):
        items = tuple(to_hashable(item) for item in obj)
        if not unorder_list:
            return items
        return tuple(sorted(items, key=_stable_sort_key))
    if isinstance(obj, set):
        return tuple(sorted((to_hashable(item) for item in obj), key=_stable_sort_key))
    if isinstance(obj, dict):
        items = ((to_hashable(key), to_hashable(value)) for key, value in obj.items())
        return tuple(sorted(items, key=_stable_sort_key))

    raise TypeError(f"Unhashable type: {type(obj)}")


def permute_tuple(element: tuple[Any, ...], perm: tuple[int, ...]) -> tuple[Any, ...]:
    assert len(element) == len(perm)
    return tuple(element[i] for i in perm)


def unorder_row(row: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(sorted(row, key=lambda value: str(value) + str(type(value))))


def quick_rej(
    result1: list[tuple[Any, ...]],
    result2: list[tuple[Any, ...]],
    order_matters: bool,
) -> bool:
    """Quickly reject result pairs that cannot be denotationally equivalent."""
    s1 = [unorder_row(row) for row in result1]
    s2 = [unorder_row(row) for row in result2]
    if order_matters:
        return s1 == s2
    return set(s1) == set(s2)


def multiset_eq(l1: list[Any], l2: list[Any]) -> bool:
    """Return whether two lists contain the same values with the same counts."""
    if len(l1) != len(l2):
        return False
    counts = defaultdict(int)
    for element in l1:
        counts[element] += 1
    for element in l2:
        counts[element] -= 1
        if counts[element] < 0:
            return False
    return True


def get_constraint_permutation(
    tab1_sets_by_columns: list[set[Any]],
    result2: list[tuple[Any, ...]],
):
    num_cols = len(result2[0])
    perm_constraints = [{i for i in range(num_cols)} for _ in range(num_cols)]
    if num_cols <= 3:
        return product(*perm_constraints)

    for _ in range(20):
        random_tab2_row = random.choice(result2)
        for tab1_col in range(num_cols):
            for tab2_col in set(perm_constraints[tab1_col]):
                if random_tab2_row[tab2_col] not in tab1_sets_by_columns[tab1_col]:
                    perm_constraints[tab1_col].remove(tab2_col)
    return product(*perm_constraints)


def result_eq(
    result1: list[tuple[Any, ...]],
    result2: list[tuple[Any, ...]],
    order_matters: bool,
) -> bool:
    """Check whether two query-result denotations are equivalent."""
    if len(result1) == 0 and len(result2) == 0:
        return True
    if len(result1) != len(result2):
        return False

    num_cols = len(result1[0])
    if len(result2[0]) != num_cols:
        return False
    if not quick_rej(result1, result2, order_matters):
        return False

    tab1_sets_by_columns = [{row[i] for row in result1} for i in range(num_cols)]
    for perm in get_constraint_permutation(tab1_sets_by_columns, result2):
        if len(perm) != len(set(perm)):
            continue
        result2_perm = (
            result2
            if num_cols == 1
            else [permute_tuple(element, perm) for element in result2]
        )
        if order_matters:
            if result1 == result2_perm:
                return True
        elif set(result1) == set(result2_perm) and multiset_eq(result1, result2_perm):
            return True
    return False


def to_tuples(result: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    keys = list(result[0].keys())
    for row in result:
        assert set(row.keys()) == set(keys)
    return [tuple(row[key] for key in keys) for row in result]


def _compare_execution(
    pred_executed: list[dict[str, Any]],
    target_executed: list[dict[str, Any]],
    order_matters: bool,
) -> float:
    """Return execution match score, considering output order when required."""
    if not pred_executed and not target_executed:
        return 1.0
    if not pred_executed or not target_executed:
        return 0.0

    gold_tuples = to_tuples(target_executed)
    pred_tuples = to_tuples(pred_executed)
    return float(result_eq(gold_tuples, pred_tuples, order_matters=order_matters))


def _hashable_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {key: to_hashable(value) for key, value in record.items()} for record in records
    ]


def _normalize_query(query: str) -> str:
    return str(query).strip().rstrip(";").strip()


def _stable_sort_key(value: Any) -> str:
    return str(value) + str(type(value))
