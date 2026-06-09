"""Executability metric for generated Cypher queries."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Protocol

from gqlalchemy import Memgraph


class QueryRunner(Protocol):
    """Minimal query execution interface used by the metric."""

    def run_query(self, query: str, timeout: int | None = None) -> list[dict[str, Any]]:
        """Execute a Cypher query and return rows as dictionaries."""


@dataclass(frozen=True)
class ExecutableResult:
    """Detailed executability result for one predicted Cypher query."""

    score: float
    pred_seconds: float | None = None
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


def executable(
    pred_cypher: str | None,
    target_cypher: str | None,
    query_runner: QueryRunner,
    timeout: int = 120,
) -> float:
    """Return 1.0 when the predicted Cypher query executes successfully."""
    del target_cypher
    return executable_result(
        pred_cypher=pred_cypher,
        query_runner=query_runner,
        timeout=timeout,
    ).score


def executable_result(
    pred_cypher: str | None,
    query_runner: QueryRunner,
    timeout: int = 120,
) -> ExecutableResult:
    """Detailed executability result for one predicted Cypher query."""
    if not pred_cypher or not str(pred_cypher).strip():
        return ExecutableResult(score=0.0, pred_error="Missing predicted Cypher")

    pred_cypher = _normalize_query(pred_cypher)
    t0 = time.time()
    try:
        query_runner.run_query(pred_cypher, timeout=timeout)
    except Exception as exc:
        return ExecutableResult(
            score=0.0,
            pred_seconds=time.time() - t0,
            pred_error=str(exc),
        )

    return ExecutableResult(score=1.0, pred_seconds=time.time() - t0)


def _normalize_query(query: str) -> str:
    return str(query).strip().rstrip(";").strip()
