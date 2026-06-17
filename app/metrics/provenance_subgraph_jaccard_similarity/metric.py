import re
import logging
import time
from collections.abc import MutableMapping
from dataclasses import asdict, dataclass
from typing import Any, List, Optional, Protocol

from gqlalchemy import Memgraph

logger = logging.getLogger(__name__)


class QueryRunner(Protocol):
    """Minimal query execution interface used by the metric."""

    def run_query(self, query: str, timeout: int | None = None) -> list[dict[str, Any]]:
        """Execute a Cypher query and return rows as dictionaries."""


@dataclass(frozen=True)
class ProvenanceSubgraphJaccardSimilarityResult:
    """Detailed PSJS result for one predicted/gold query pair."""

    score: float
    target_seconds: float | None = None
    pred_seconds: float | None = None
    target_error: str | None = None
    pred_error: str | None = None
    target_node_count: int | None = None
    pred_node_count: int | None = None
    intersection_node_count: int | None = None
    union_node_count: int | None = None
    target_warning: str | None = None
    pred_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProvenanceNodeSetResult:
    """Executed provenance node-id set for one Cypher query."""

    node_ids: frozenset[Any] | None = None
    seconds: float | None = None
    error: str | None = None
    warning: str | None = None


@dataclass(frozen=True)
class MatchExtractionResult:
    query: str | None
    error: str | None = None
    warning: str | None = None
    approximate: bool = False


@dataclass(frozen=True)
class ProvenanceQueryBuildResult:
    query: str | None
    error: str | None = None
    warning: str | None = None
    approximate: bool = False


class MemgraphQueryRunner:
    """Query runner backed by the same Memgraph connection style as the app."""

    def __init__(self, host: str, port: int):
        self.db = Memgraph(host=host, port=port)

    def run_query(self, query: str, timeout: int | None = None) -> list[dict[str, Any]]:
        # gqlalchemy does not expose a per-call timeout here; the argument is kept
        # for compatibility with the metric interface.
        del timeout
        return list(self.db.execute_and_fetch(_normalize_query(query)))


def split_by_union(cypher: str) -> List[str]:
    """
    If the cypher query is a UNION of multiple queries, we cannot simply attach `RETURN *` to the MATCH clause
    to get its provenance subgraph. Therefore, we split the cypher query by UNION and get the provenance subgraph
    for each subquery separately.
    """
    pattern = re.compile(r'\bUNION(?:\s+ALL)?\b', flags=re.IGNORECASE)
    masked_cypher = _mask_quoted_and_commented(cypher)
    split_queries = []
    start = 0
    brace_depth = 0
    index = 0
    while index < len(masked_cypher):
        char = masked_cypher[index]
        if char == "{":
            brace_depth += 1
            index += 1
            continue
        if char == "}":
            brace_depth = max(0, brace_depth - 1)
            index += 1
            continue

        match = pattern.match(masked_cypher, index)
        if match is None:
            index += 1
            continue
        if brace_depth != 0:
            index = match.end()
            continue
        split_queries.append(cypher[start:match.start()].strip())
        start = match.end()
        index = match.end()
    split_queries.append(cypher[start:].strip())
    return [query for query in split_queries if query]


def provenance_branch_cyphers(cypher: str) -> List[str]:
    cypher = _strip_leading_query_modifiers(_normalize_query(cypher))
    top_level_call_inner = extract_top_level_call_inner_query(cypher)
    if top_level_call_inner is not None:
        return split_by_union(top_level_call_inner)
    return split_by_union(cypher)


def extract_top_level_call_inner_query(cypher: str) -> str | None:
    """Return the inner query from a top-level ``CALL { ... }`` block."""
    masked_cypher = _mask_quoted_and_commented(cypher)
    match = re.match(r'\s*CALL\s*\{', masked_cypher, flags=re.IGNORECASE)
    if match is None:
        return None

    opening_brace = masked_cypher.find("{", match.start(), match.end())
    if opening_brace < 0:
        return None
    closing_brace = matching_closing_brace(masked_cypher, opening_brace)
    if closing_brace is None:
        return None

    trailing_query = cypher[closing_brace + 1:].strip()
    if trailing_query and not _clause_starts_with_any(trailing_query, ["WITH", "RETURN"]):
        return None
    return cypher[opening_brace + 1:closing_brace].strip()


def matching_closing_brace(masked_cypher: str, opening_brace: int) -> int | None:
    depth = 0
    for index in range(opening_brace, len(masked_cypher)):
        char = masked_cypher[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def split_cypher_into_clauses(cypher_query: str) -> list:
    """
    Splits a Cypher query into its constituent clauses.

    Args:
        cypher_query (str): The Cypher query to split.

    Returns:
        list: A list of clauses as strings.

    Example:
        Input:  "MATCH (p:Player)-[:playsFor]->(t:Team) WHERE t.name = 'Chicago Bulls' RETURN p.name, t.name"
        Output: ['MATCH (p:Player)-[:playsFor]->(t:Team)', 'WHERE t.name = 'Chicago Bulls'', 'RETURN p.name, t.name']
    """
    clause_pattern = (
        r'\b(OPTIONAL\s+MATCH|ORDER\s+BY|MATCH|WHERE|RETURN|UNION|WITH|'
        r'CREATE|SET|DELETE|MERGE|UNWIND|LIMIT|SKIP|FOREACH|CALL|YIELD)\b'
    )
    masked_query = _mask_quoted_and_commented(cypher_query)

    # Find clause headers and their positions
    matches = list(re.finditer(clause_pattern, masked_query, flags=re.IGNORECASE))

    # Extract clauses based on their positions
    clauses = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(cypher_query)
        clauses.append(cypher_query[start:end].strip())

    return clauses


def extract_match_cypher(cypher: str) -> Optional[str]:
    return extract_match_cypher_result(cypher).query


def extract_match_cypher_result(cypher: str) -> MatchExtractionResult:
    cypher = _strip_leading_query_modifiers(_normalize_query(cypher))
    clauses = split_cypher_into_clauses(cypher)
    if not clauses or not _clause_starts_with_any(clauses[0], ['MATCH', 'OPTIONAL MATCH']):
        return MatchExtractionResult(
            query=None,
            error="Unsupported query shape: no initial MATCH/OPTIONAL MATCH block",
        )

    match_clauses = []
    warning = None
    approximate = False
    for clause in clauses:
        if not _clause_starts_with_any(clause, ['MATCH', 'OPTIONAL MATCH', 'WITH', 'WHERE']):
            break
        if clause_starts_with(clause, 'WITH'):
            if _contains_as_keyword(clause):
                warning = "Stopped provenance extraction at WITH alias/aggregation"
                approximate = True
                break
            else:  # We allow non-aliased WITH clauses between MATCH and WHERE
                match_clauses.append('WITH *')
        else:
            match_clauses.append(clause)

    # Remove trailing WITH clauses
    while match_clauses and clause_starts_with(match_clauses[-1], 'WITH'):
        match_clauses.pop()

    if not match_clauses:
        return MatchExtractionResult(
            query=None,
            error="Unsupported query shape: no extractable MATCH/OPTIONAL MATCH block",
        )
    return MatchExtractionResult(
        query=' '.join(match_clauses),
        warning=warning,
        approximate=approximate,
    )


def clause_starts_with(clause: str, keyword: str) -> bool:
    keyword_pattern = r'\s+'.join(re.escape(part) for part in keyword.split())
    return re.match(rf'^\s*{keyword_pattern}\b', clause, flags=re.IGNORECASE) is not None


def _clause_starts_with_any(clause: str, keywords: list[str]) -> bool:
    return any(clause_starts_with(clause, keyword) for keyword in keywords)


def add_variables(match_cypher: str) -> str:
    """
    Adds temporary variables to relationships and nodes in a Cypher MATCH query.

    Args:
        match_cypher (str): Input Cypher MATCH query.

    Returns:
        str: Updated Cypher MATCH query with temporary variables.

    Example:
        Input:  MATCH (p:Player)-[:playsFor]-(:Team {name:"Sacramento Kings"})
        Output: MATCH (p:Player)-[rtmp0:playsFor]-(ntmp0:Team {name:"Sacramento Kings"})
    """
    node_counter = 0
    relationship_counter = 0

    def replace_node(match: re.Match[str]) -> str:
        nonlocal node_counter
        content = match.group(1).strip()
        if _node_has_variable(content):
            return match.group(0)
        if content.startswith("{"):
            replacement = f"(ntmp{node_counter} {content})"
        else:
            replacement = f"(ntmp{node_counter}{content})"
        node_counter += 1
        return replacement

    def replace_relationship(match: re.Match[str]) -> str:
        nonlocal relationship_counter
        content = match.group(1).strip()
        if _relationship_has_variable(content) or "*" in content:
            return match.group(0)
        if content.startswith("{"):
            replacement = f"[rtmp{relationship_counter} {content}]"
        else:
            replacement = f"[rtmp{relationship_counter}{content}]"
        relationship_counter += 1
        return replacement

    clauses = split_cypher_into_clauses(match_cypher)
    for i, clause in enumerate(clauses):
        if clause_starts_with(clause, 'MATCH') or clause_starts_with(clause, 'OPTIONAL MATCH'):
            # Replace relationships first
            clause = re.sub(r'\[([^\]]*)\]', replace_relationship, clause)

            # Replace nodes with unique variables
            clauses[i] = re.sub(r'\(([^()]*)\)', replace_node, clause)

    return ' '.join(clauses)


def extract_node_variables(match_cypher: str) -> List[str]:
    # Replace property blocks with dummy text
    match_cypher = re.sub(r'\{[^}]*\}', '{dummy}', match_cypher)

    vars = []
    clauses = split_cypher_into_clauses(match_cypher)
    for clause in clauses:
        if clause_starts_with(clause, 'MATCH') or clause_starts_with(clause, 'OPTIONAL MATCH'):
            for match in re.finditer(r'\(([^()]*)\)', clause):
                variable_match = re.match(r'\s*([A-Za-z_]\w*)\b', match.group(1))
                if variable_match:
                    vars.append(variable_match.group(1))
    return sorted(list(set(vars)))


def extract_relationship_variables(match_cypher: str) -> List[str]:
    pattern = r'-\[(\w+)(?::|\])'
    vars = []
    clauses = split_cypher_into_clauses(match_cypher)
    for clause in clauses:
        if clause_starts_with(clause, 'MATCH') or clause_starts_with(clause, 'OPTIONAL MATCH'):
            vars += re.findall(pattern, clause)
    return sorted(list(set(vars)))


def build_ps_cypher(cypher: str, return_var='node_id', node_element_id_only=False) -> ProvenanceQueryBuildResult:
    """
    Get the Cypher for fetching the provenance subgraph of the given Cypher query.

    node_element_id_only:
        If True, return only the Memgraph node ids in the provenance subgraph (used for computing PSJS efficiently)
        If False, return the matched nodes and relationships in the provenance subgraph (used for visualization)
    """
    logger.debug(f'Getting provenance subgraph for cypher: {cypher}')

    cyphers = provenance_branch_cyphers(cypher)
    ps_cyphers = []
    warnings = []
    approximate = False
    for sub_cypher in cyphers:
        match_result = extract_match_cypher_result(sub_cypher)
        if match_result.error:
            return ProvenanceQueryBuildResult(
                query=None,
                error=f"{match_result.error}: {sub_cypher}",
            )
        if match_result.warning:
            warnings.append(match_result.warning)
        approximate = approximate or match_result.approximate
        match_cypher = add_variables(match_result.query or "")
        logger.debug(f'match_cypher: {match_cypher}')
        node_vars = extract_node_variables(match_cypher)
        rel_vars = extract_relationship_variables(match_cypher)
        if node_element_id_only:
            node_expr = ' + '.join(f'collect(distinct id({var}))' for var in node_vars)
            node_expr = node_expr if node_expr else "[]"
            ps_cyphers.append(
                f'{match_cypher} WITH {node_expr} AS node_ids '
                f'UNWIND node_ids AS node_id '
                f'WITH node_id WHERE node_id IS NOT NULL '
                f'RETURN node_id AS {return_var}'
            )
        else:
            node_expr = ' + '.join(f'collect(distinct {var})' for var in node_vars)
            node_expr = node_expr if node_expr else "[]"
            rel_expr = ' + '.join(f'collect(distinct {var})' for var in rel_vars)
            rel_expr = rel_expr if rel_expr else "[]"
            ps_cyphers.append(f'{match_cypher} RETURN {node_expr} AS nodes, {rel_expr} AS relationships')

    if len(ps_cyphers) == 0:
        return ProvenanceQueryBuildResult(
            query=None,
            error=f'No MATCH clause found in Cypher: {cypher}',
        )
    ps_cypher = ' UNION '.join(ps_cyphers)
    logger.debug(f'Provenance subgraph cypher: {ps_cypher}')
    return ProvenanceQueryBuildResult(
        query=ps_cypher,
        warning='; '.join(sorted(set(warnings))) or None,
        approximate=approximate,
    )


def get_ps_cypher(cypher: str, return_var='node_id', node_element_id_only=False) -> str:
    result = build_ps_cypher(
        cypher=cypher,
        return_var=return_var,
        node_element_id_only=node_element_id_only,
    )
    if result.error:
        raise ValueError(result.error)
    ps_cypher = result.query
    if ps_cypher is None:
        raise ValueError(f'Could not build provenance Cypher for: {cypher}')
    return ps_cypher


def provenance_subgraph_jaccard_similarity(pred_cypher: str | None,
                                           target_cypher: str | None,
                                           query_runner: QueryRunner,
                                           timeout: int = 120) -> float:
    """Return Jaccard similarity between predicted and target provenance node sets."""
    return provenance_subgraph_jaccard_similarity_result(
        pred_cypher=pred_cypher,
        target_cypher=target_cypher,
        query_runner=query_runner,
        timeout=timeout,
    ).score


def provenance_subgraph_jaccard_similarity_result(
    pred_cypher: str | None,
    target_cypher: str | None,
    query_runner: QueryRunner,
    timeout: int = 120,
    target_cache: MutableMapping[str, ProvenanceNodeSetResult] | None = None,
) -> ProvenanceSubgraphJaccardSimilarityResult:
    """Detailed PSJS for two Cypher queries on the currently loaded graph."""
    if not target_cypher or not str(target_cypher).strip():
        return ProvenanceSubgraphJaccardSimilarityResult(
            score=0.0,
            target_error="Missing target Cypher",
        )
    if not pred_cypher or not str(pred_cypher).strip():
        return ProvenanceSubgraphJaccardSimilarityResult(
            score=0.0,
            pred_error="Missing predicted Cypher",
        )

    pred_cypher = _normalize_query(pred_cypher)
    target_cypher = _normalize_query(target_cypher)
    target_cache_hit = False
    target_node_result = (
        target_cache.get(target_cypher) if target_cache is not None else None
    )
    if target_node_result is not None:
        target_cache_hit = True
        if target_node_result.error:
            return ProvenanceSubgraphJaccardSimilarityResult(
                score=0.0,
                target_seconds=_cached_seconds(target_node_result),
                target_error=target_node_result.error,
                target_warning=target_node_result.warning,
            )
        target_warning = target_node_result.warning
    else:
        target_build = build_ps_cypher(
            target_cypher,
            node_element_id_only=True,
            return_var='node_id1',
        )
        if target_build.error:
            target_node_result = ProvenanceNodeSetResult(
                error=target_build.error,
                warning=target_build.warning,
            )
            if target_cache is not None:
                target_cache[target_cypher] = target_node_result
            return ProvenanceSubgraphJaccardSimilarityResult(
                score=0.0,
                target_error=target_build.error,
                target_warning=target_build.warning,
            )
        target_ps_cypher = target_build.query or ""
        target_warning = target_build.warning

    pred_build = build_ps_cypher(pred_cypher, node_element_id_only=True, return_var='node_id2')
    if pred_build.error:
        return ProvenanceSubgraphJaccardSimilarityResult(
            score=0.0,
            pred_error=pred_build.error,
            target_warning=target_warning,
            pred_warning=pred_build.warning,
        )
    pred_ps_cypher = pred_build.query or ""

    # psjs_cypher = f'CALL {{ {target_ps_cypher} }} CALL {{ {pred_ps_cypher} }} ' \
    #               'WITH collect(DISTINCT elemId1) as target_ps, collect(DISTINCT elemId2) as pred_ps ' \
    #               'WITH size(apoc.coll.intersection(target_ps, pred_ps)) as I, size(apoc.coll.union(target_ps, pred_ps)) as U ' \
    #               'RETURN CASE WHEN U = 0 THEN 0.0 ELSE 1.0 * I / U END as PSJS'
    # logger.debug(f'PSJS cypher: {psjs_cypher}')

    if target_node_result is None:
        target_node_result = provenance_node_set_result(
            ps_cypher=target_ps_cypher,
            return_var='node_id1',
            query_runner=query_runner,
            timeout=timeout,
            warning=target_warning,
        )
        if target_cache is not None:
            target_cache[target_cypher] = target_node_result
    target_seconds = (
        _cached_seconds(target_node_result)
        if target_cache_hit
        else target_node_result.seconds
    )
    if target_node_result.error:
        return ProvenanceSubgraphJaccardSimilarityResult(
            score=0.0,
            target_seconds=target_seconds,
            target_error=target_node_result.error,
            target_warning=target_node_result.warning,
        )
    target_ps = set(target_node_result.node_ids or frozenset())

    pred_node_result = provenance_node_set_result(
        ps_cypher=pred_ps_cypher,
        return_var='node_id2',
        query_runner=query_runner,
        timeout=timeout,
        warning=pred_build.warning,
    )
    if pred_node_result.error:
        return ProvenanceSubgraphJaccardSimilarityResult(
            score=0.0,
            target_seconds=target_seconds,
            pred_seconds=pred_node_result.seconds,
            pred_error=pred_node_result.error,
            target_node_count=len(target_ps),
            target_warning=target_node_result.warning,
            pred_warning=pred_node_result.warning,
        )
    pred_seconds = pred_node_result.seconds
    pred_ps = set(pred_node_result.node_ids or frozenset())

    intersection_size = len(target_ps.intersection(pred_ps))
    union_size = len(target_ps.union(pred_ps))
    psjs = jaccard_similarity(target_ps, pred_ps)
    return ProvenanceSubgraphJaccardSimilarityResult(
        score=psjs,
        target_seconds=target_seconds,
        pred_seconds=pred_seconds,
        target_node_count=len(target_ps),
        pred_node_count=len(pred_ps),
        intersection_node_count=intersection_size,
        union_node_count=union_size,
        target_warning=target_node_result.warning,
        pred_warning=pred_node_result.warning,
    )


def provenance_node_set_result(
    *,
    ps_cypher: str,
    return_var: str,
    query_runner: QueryRunner,
    timeout: int,
    warning: str | None = None,
) -> ProvenanceNodeSetResult:
    """Execute one provenance Cypher query and return its node-id set."""
    t0 = time.time()
    try:
        result = query_runner.run_query(ps_cypher, timeout=timeout)
        node_ids = frozenset(
            record[return_var]
            for record in result
            if record.get(return_var) is not None
        )
    except Exception as exc:
        return ProvenanceNodeSetResult(
            seconds=time.time() - t0,
            error=str(exc),
            warning=warning,
        )
    return ProvenanceNodeSetResult(
        node_ids=node_ids,
        seconds=time.time() - t0,
        warning=warning,
    )


def jaccard_similarity(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _cached_seconds(result: ProvenanceNodeSetResult) -> float | None:
    if result.seconds is None:
        return None
    return 0.0


def _normalize_query(query: str) -> str:
    return str(query).strip().rstrip(";").strip()


def _mask_quoted_and_commented(query: str) -> str:
    chars = list(query)
    i = 0
    quote = None
    while i < len(chars):
        char = chars[i]
        next_char = chars[i + 1] if i + 1 < len(chars) else ''
        if quote:
            if char == '\\':
                chars[i] = ' '
                if i + 1 < len(chars):
                    chars[i + 1] = ' '
                i += 2
                continue
            chars[i] = ' '
            if char == quote:
                quote = None
            i += 1
            continue
        if char in {"'", '"', '`'}:
            quote = char
            chars[i] = ' '
            i += 1
            continue
        if char == '/' and next_char == '/':
            chars[i] = chars[i + 1] = ' '
            i += 2
            while i < len(chars) and chars[i] != '\n':
                chars[i] = ' '
                i += 1
            continue
        if char == '/' and next_char == '*':
            chars[i] = chars[i + 1] = ' '
            i += 2
            while i + 1 < len(chars) and not (chars[i] == '*' and chars[i + 1] == '/'):
                chars[i] = ' '
                i += 1
            if i + 1 < len(chars):
                chars[i] = chars[i + 1] = ' '
                i += 2
            continue
        i += 1
    return ''.join(chars)


def _strip_leading_query_modifiers(cypher: str) -> str:
    stripped = cypher.lstrip()
    for keyword in ("EXPLAIN", "PROFILE"):
        if re.match(rf'^{keyword}\b', stripped, flags=re.IGNORECASE):
            return stripped.split(None, 1)[1] if len(stripped.split(None, 1)) == 2 else ""
    return stripped


def _contains_as_keyword(clause: str) -> bool:
    return re.search(r'\bAS\b', _mask_quoted_and_commented(clause), flags=re.IGNORECASE) is not None


def _node_has_variable(content: str) -> bool:
    if not content or content.startswith((':', '{')):
        return False
    return re.match(r'^[A-Za-z_]\w*(?:\s|:|\{|\))?', content) is not None


def _relationship_has_variable(content: str) -> bool:
    if not content or content.startswith((':', '{')):
        return False
    return re.match(r'^[A-Za-z_]\w*(?:\s|:|\{|\*|\])?', content) is not None
