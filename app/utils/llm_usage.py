from __future__ import annotations

from copy import deepcopy
from numbers import Number
from typing import Any


USAGE_SESSION_KEY = "llm_usage"

TOKEN_TOTAL_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "reasoning_tokens",
    "cached_tokens",
    "cache_write_tokens",
)


def new_usage_tracker() -> dict[str, Any]:
    """Create an empty per-question LLM usage accumulator."""
    return {
        "llm_calls": 0,
        "uncounted_llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "cached_tokens": 0,
        "cache_write_tokens": 0,
        "cost": None,
        "by_node": {},
        "calls": [],
    }


def usage_snapshot(
    tracker: dict[str, Any] | None,
    *,
    include_by_node: bool = True,
    include_calls: bool = True,
) -> dict[str, Any]:
    """Return a JSON-serializable copy of accumulated usage."""
    snapshot = deepcopy(tracker) if tracker is not None else new_usage_tracker()
    if not include_by_node:
        snapshot.pop("by_node", None)
    if not include_calls:
        snapshot.pop("calls", None)
    return snapshot


def unwrap_invocation_result(result: Any) -> tuple[Any, Any, Any | None]:
    """Unwrap LangChain structured-output results while preserving the raw response.

    `with_structured_output(..., include_raw=True)` returns a dict with `raw`,
    `parsed`, and `parsing_error`. Graph nodes should keep receiving `parsed`,
    but token usage lives on `raw`.
    """
    if isinstance(result, dict) and {"raw", "parsed", "parsing_error"} <= set(result):
        return result.get("parsed"), result.get("raw"), result.get("parsing_error")
    return result, result, None


def record_response_usage(
    tracker: dict[str, Any] | None,
    response: Any,
    *,
    node_name: str,
    attempt: int,
) -> None:
    """Record token usage from one LLM response if the provider exposed it."""
    if tracker is None or response is None:
        return

    usage = extract_usage(response)
    call = {
        "node_name": node_name,
        "attempt": attempt,
        "usage_available": usage is not None,
        "model": _response_model(response),
        "response_id": _response_id(response),
    }

    tracker["llm_calls"] += 1
    if usage is None:
        tracker["uncounted_llm_calls"] += 1
        tracker["calls"].append(call)
        _add_node_call(tracker, node_name, counted=False)
        return

    call.update(usage)
    tracker["calls"].append(call)
    for field in TOKEN_TOTAL_FIELDS:
        tracker[field] += usage.get(field) or 0

    cost = usage.get("cost")
    if cost is not None:
        tracker["cost"] = (tracker["cost"] or 0.0) + cost

    _add_node_call(tracker, node_name, counted=True, usage=usage)


def extract_usage(response: Any) -> dict[str, Any] | None:
    """Extract normalized token/cost usage from common LangChain response shapes."""
    response_metadata = _as_mapping(getattr(response, "response_metadata", None))
    usage_metadata = _as_mapping(getattr(response, "usage_metadata", None))
    direct_usage = _as_mapping(getattr(response, "usage", None))

    raw_usage = _first_mapping(
        response_metadata.get("token_usage"),
        response_metadata.get("usage"),
        direct_usage,
        usage_metadata,
    )
    if raw_usage is None:
        return None

    normalized = {
        "prompt_tokens": _first_int(raw_usage, "prompt_tokens", "input_tokens"),
        "completion_tokens": _first_int(
            raw_usage,
            "completion_tokens",
            "output_tokens",
        ),
        "total_tokens": _first_int(raw_usage, "total_tokens"),
        "reasoning_tokens": _reasoning_tokens(raw_usage),
        "cached_tokens": _cached_tokens(raw_usage),
        "cache_write_tokens": _cache_write_tokens(raw_usage),
        "cost": _number_or_none(raw_usage.get("cost")),
        "raw_usage": deepcopy(raw_usage),
    }

    if normalized["total_tokens"] is None:
        prompt_tokens = normalized["prompt_tokens"] or 0
        completion_tokens = normalized["completion_tokens"] or 0
        if prompt_tokens or completion_tokens:
            normalized["total_tokens"] = prompt_tokens + completion_tokens

    if not any(normalized.get(field) is not None for field in TOKEN_TOTAL_FIELDS):
        return None

    return normalized


def _add_node_call(
    tracker: dict[str, Any],
    node_name: str,
    *,
    counted: bool,
    usage: dict[str, Any] | None = None,
) -> None:
    by_node = tracker.setdefault("by_node", {})
    node_usage = by_node.setdefault(
        node_name,
        {
            "llm_calls": 0,
            "uncounted_llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "reasoning_tokens": 0,
            "cached_tokens": 0,
            "cache_write_tokens": 0,
            "cost": None,
        },
    )
    node_usage["llm_calls"] += 1
    if not counted or usage is None:
        node_usage["uncounted_llm_calls"] += 1
        return

    for field in TOKEN_TOTAL_FIELDS:
        node_usage[field] += usage.get(field) or 0
    cost = usage.get("cost")
    if cost is not None:
        node_usage["cost"] = (node_usage["cost"] or 0.0) + cost


def _first_mapping(*values: Any) -> dict[str, Any] | None:
    for value in values:
        mapped = _as_mapping(value)
        if mapped:
            return mapped
    return None


def _as_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        dumped = value.model_dump()
        return dumped if isinstance(dumped, dict) else {}
    return {}


def _first_int(mapping: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        number = _int_or_none(mapping.get(key))
        if number is not None:
            return number
    return None


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            parsed = float(value)
        except ValueError:
            return None
        if parsed.is_integer():
            return int(parsed)
    return None


def _number_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, Number):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _details(mapping: dict[str, Any], *keys: str) -> dict[str, Any]:
    for key in keys:
        value = _as_mapping(mapping.get(key))
        if value:
            return value
    return {}


def _reasoning_tokens(mapping: dict[str, Any]) -> int | None:
    details = _details(
        mapping,
        "completion_tokens_details",
        "output_token_details",
    )
    return _first_int(details, "reasoning_tokens", "reasoning")


def _cached_tokens(mapping: dict[str, Any]) -> int | None:
    details = _details(
        mapping,
        "prompt_tokens_details",
        "input_token_details",
    )
    return _first_int(details, "cached_tokens", "cache_read", "cache_read_tokens")


def _cache_write_tokens(mapping: dict[str, Any]) -> int | None:
    details = _details(
        mapping,
        "prompt_tokens_details",
        "input_token_details",
    )
    return _first_int(
        details,
        "cache_write_tokens",
        "cache_creation",
        "cache_creation_tokens",
    )


def _response_model(response: Any) -> Any:
    metadata = _as_mapping(getattr(response, "response_metadata", None))
    return metadata.get("model_name") or metadata.get("model")


def _response_id(response: Any) -> Any:
    metadata = _as_mapping(getattr(response, "response_metadata", None))
    return metadata.get("id")
