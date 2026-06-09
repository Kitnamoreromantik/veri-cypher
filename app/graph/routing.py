ROUTE_ACCEPT = "Accept"
ROUTE_REVISE_QUERY = "Revise query"
ROUTE_VALIDATE_ENTITIES = "Validate entities"

EXECUTION_ERROR_PATTERNS_FOR_DIRECT_REVISION = (
    "mismatched input",
    "syntax error",
    "parsing error",
    "parse error",
    "expected",
    "must be either",
    "argument at position",
    "type mismatch",
    "not defined for values of type",
    "invalid input",
    "result too large",
    "too large for verifier prompt",
    "overly broad result",
)

EXECUTION_ERROR_PATTERNS_FOR_ENTITY_VALIDATION = (
    "unknown label",
    "unknown relationship",
    "unknown property",
    "does not exist",
    "not found",
)


def _extract_execution_error(query_result) -> str | None:
    if isinstance(query_result, list) and len(query_result) == 1:
        row = query_result[0]
        if isinstance(row, dict) and set(row) == {"error"}:
            return str(row["error"])
    return None


def infer_query_routing_decision(
    query_evaluation: str | None,
    query_result,
    llm_routing_decision: str | None = None,
) -> str:
    if query_evaluation == "Accept":
        return ROUTE_ACCEPT

    execution_error = _extract_execution_error(query_result)
    if execution_error:
        error_text = execution_error.lower()
        if any(
            pattern in error_text
            for pattern in EXECUTION_ERROR_PATTERNS_FOR_DIRECT_REVISION
        ):
            return ROUTE_REVISE_QUERY
        if any(
            pattern in error_text
            for pattern in EXECUTION_ERROR_PATTERNS_FOR_ENTITY_VALIDATION
        ):
            return ROUTE_VALIDATE_ENTITIES

    if llm_routing_decision in {
        ROUTE_ACCEPT,
        ROUTE_REVISE_QUERY,
        ROUTE_VALIDATE_ENTITIES,
    }:
        return llm_routing_decision

    if query_evaluation == "Error or empty":
        return ROUTE_VALIDATE_ENTITIES

    return ROUTE_REVISE_QUERY
