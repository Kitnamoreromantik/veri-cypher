# TODO: check paths hopwise e.g.

# MATCH (roof:IfcRoof)-[:RELATINGSTRUCTURE]->(structure:IfcBuildingStorey)-[:RELATEDELEMENTS]->(:IfcSpace)-[:BaseQuantities]->(quantityVolume:IfcQuantityVolume)
# RETURN roof, structure, quantityVolume

# OPTIONAL MATCH (roof:IfcRoof)
# WITH roof
# OPTIONAL MATCH (roof)-[:RELATINGSTRUCTURE]->(structure:IfcBuildingStorey)
# WITH roof, structure
# OPTIONAL MATCH (structure)-[:RELATEDELEMENTS]->(space:IfcSpace)
# WITH roof, structure, space
# OPTIONAL MATCH (space)-[:BaseQuantities]->(quantityVolume:IfcQuantityVolume)
# RETURN
#   roof IS NOT NULL AS has_roof,
#   structure IS NOT NULL AS has_structure,
#   space IS NOT NULL AS has_space,
#   quantityVolume IS NOT NULL AS has_quantity

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mgclient
from rapidfuzz import fuzz, process
from rich import print
from rich.panel import Panel

from utils.code import LLMInvocationError, try_invoke_with_retries
from utils.logger import dump_pretty_json, logger
from utils.session import get_llm_nodes, get_session

from ..states.state import MySubgraphState
from .base import node

PROPERTY_SUGGESTION_SEMANTIC_CANDIDATE_LIMIT = 10
PROPERTY_SUGGESTION_PROMPT_TOKEN_LIMIT = 3_000
PROPERTY_SUGGESTION_CHARS_PER_TOKEN = 3


def _cypher_identifier(name: Any) -> str:
    """Quote a Cypher identifier for labels and property names."""
    return f"`{str(name).replace('`', '``')}`"


def _iter_scalar_values(value: Any):
    if value is None:
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _iter_scalar_values(item)
        return
    yield value


def _dedupe_preserving_order(values: list[Any]) -> list[Any]:
    seen = set()
    deduped = []
    for value in values:
        key = str(value)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(value)
    return deduped


def normalize_property_candidates(raw_values: list[Any]) -> list[str]:
    """
    Convert DB property values into scalar string candidates.

    Memgraph properties may be lists. The hallucination checker validates literal
    values like "Austria", so a DB value ["Austria", "Czech Republic"] should
    contribute both scalar candidates instead of being compared or sorted as a
    list.
    """
    scalar_values = [
        scalar
        for raw_value in raw_values
        for scalar in _iter_scalar_values(raw_value)
        if scalar is not None
    ]
    return [str(value) for value in _dedupe_preserving_order(scalar_values)]


def _is_missing_property_value(value: Any) -> bool:
    return value is None or value == "None"


def format_validation_result(result: Any, ok_message: str) -> str:
    if result:
        return dump_pretty_json(result)
    return f"OK - {ok_message}"


def _llm_retry_kwargs(node_name: str) -> dict[str, Any]:
    user_session = get_session()
    if user_session is None:
        return {"node_name": node_name}
    return {
        "max_retries": user_session.get("max_llm_api_error_retries"),
        "timeout_seconds": user_session.get("llm_request_timeout_seconds"),
        "node_name": node_name,
    }


def _require_session_value(key: str):
    user_session = get_session()
    value = user_session.get(key) if user_session is not None else None
    if value is None:
        raise RuntimeError(
            f"Missing session value '{key}'. It must come from the experiment YAML."
        )
    return value


def _estimate_prompt_tokens(text: str) -> int:
    return max(
        1,
        (len(text) + PROPERTY_SUGGESTION_CHARS_PER_TOKEN - 1)
        // PROPERTY_SUGGESTION_CHARS_PER_TOKEN,
    )


def _build_property_suggestion_prompt(value: Any, candidates: list[str]) -> str:
    return f"""The property `{value}` was extracted from a user query but doesn't exist in the current schema.
                From the existing properties and their values: \n PROPERTIES {str(candidates)} \n select up to 3 semantically relevant alternatives to `{value}`.
                Return your answer as list of strings only, like:
                [suggested_prop_1, suggested_prop_2, suggested_prop_3]
                If no relevant suggestions can be made, return an empty list: []
                Do not include explanations or formatting.
                Do not invent non-existing properties. ONLY select from existing PROPERTIES given above.
                Do not use \\ or any other formatting in the answer.
                """


def _fit_property_suggestion_prompt(
    value: Any,
    candidates: list[str],
    *,
    token_limit: int = PROPERTY_SUGGESTION_PROMPT_TOKEN_LIMIT,
) -> tuple[str | None, list[str], int]:
    prompt_candidates = candidates[:PROPERTY_SUGGESTION_SEMANTIC_CANDIDATE_LIMIT]
    last_estimated_tokens = _estimate_prompt_tokens(
        _build_property_suggestion_prompt(value, [])
    )
    while prompt_candidates:
        prompt = _build_property_suggestion_prompt(value, prompt_candidates)
        estimated_tokens = _estimate_prompt_tokens(prompt)
        last_estimated_tokens = estimated_tokens
        if estimated_tokens <= token_limit:
            return prompt, prompt_candidates, estimated_tokens
        prompt_candidates = prompt_candidates[:-1]

    return None, [], last_estimated_tokens


async def analyze_property_hallucination(
    extracted_prop: Dict[str, Any],
    existing_props: Dict[str, Any],
    model,
    top_k: int = 3,
    similarity_threshold: int = 70,
) -> Optional[Dict[str, Any]]:
    """
    Detect hallucinations in property key or value:
    - Use fuzzy match for top-k alternatives
    - Call LLM for semantically relevant alternatives

    Returns None if no issue is found.
    """
    if not extracted_prop:
        return None

    key = next(iter(extracted_prop))
    value = extracted_prop[key]
    value_text = str(value)
    candidates = [str(candidate) for candidate in existing_props.get(key, [])]
    result: Dict[str, Any] = {"Validated node property used in the query": value}

    if value_text not in candidates:
        if not candidates:
            result["Suggested node property corrections"] = []
            result["Other found semantically relevant property suggestions"] = (
                "No existing non-null values were found for this property."
            )
            return result

        # Step 1: Fuzzy top-k suggestions
        semantic_candidate_limit = max(
            top_k,
            PROPERTY_SUGGESTION_SEMANTIC_CANDIDATE_LIMIT,
        )
        fuzzy_matches: List[Tuple[str, int, Any]] = process.extract(
            value_text, candidates, scorer=fuzz.ratio, limit=semantic_candidate_limit
        )
        display_fuzzy_matches = [
            m for m in fuzzy_matches[:top_k] if m[1] >= similarity_threshold
        ]
        result["Suggested node property corrections"] = [
            {"Property": match, "Levenstein similarity score": score}
            for match, score, _ in display_fuzzy_matches
        ]

        semantic_candidates = [
            match
            for match, _, _ in fuzzy_matches[
                :PROPERTY_SUGGESTION_SEMANTIC_CANDIDATE_LIMIT
            ]
        ]
        prompt, prompt_candidates, estimated_tokens = _fit_property_suggestion_prompt(
            value,
            semantic_candidates,
        )
        result["Semantic suggestion candidate count"] = len(prompt_candidates)
        result["Total existing candidate count"] = len(candidates)
        result["Semantic suggestion prompt estimated tokens"] = estimated_tokens

        if prompt is None:
            result["Other found semantically relevant property suggestions"] = (
                "Semantic suggestion skipped: bounded candidate prompt would exceed "
                f"{PROPERTY_SUGGESTION_PROMPT_TOKEN_LIMIT} estimated tokens."
            )
            return result

        payload = [{"role": "user", "content": prompt}]
        try:
            llm_response = await try_invoke_with_retries(
                model,
                payload,
                **_llm_retry_kwargs("Property suggestion LLM"),
            )
            result["Other found semantically relevant property suggestions"] = (
                llm_response.content
                if llm_response is not None
                else "LLM call returned no response after retries."
            )
        except LLMInvocationError:
            raise
        except Exception as e:
            result["Other found semantically relevant property suggestions"] = (
                f"LLM call failed: {e}"
            )

        # result["relevant_properties"] = [{k: existing_props[k]} for k in candidates]
        return result

    else:
        return None

    # Key exists so check its value - might be a risk of filtering over hallucainated values.
    existing_value = candidates
    if (
        isinstance(value, str)
        and isinstance(existing_value, str)
        and value.lower() != existing_value.lower()
    ):
        # Fuzzy match on values
        val_score = fuzz.ratio(value, existing_value)
        if val_score < similarity_threshold:
            result.update(
                {
                    "Existing in DB node property value": existing_value,
                    "Likely hallucinated property value used in the query": value,
                    "Suggested property value": existing_value,
                    # "value_similarity_score": val_score,
                }
            )

            # Semantic alternatives to the value
            prompt = f"""The value `{value}` for property `{key}` may be incorrect. 
                         Given existing value for this property `{existing_value}` and also other properties {str(existing_props)}, 
                         select FROM THEM semantically valid property-value alternatives that can be used in Cypher query to filter or for other purposes.
                         Do not include explanations or formatting.
                         Return your answer as list of strings suggestions only, like: "[suggested_prop_1 = value, suggested_prop_2 = value, ...]".
                         Do not use \n or any other formatting in the answer.
                         """
            payload = [{"role": "user", "content": prompt}]
            try:
                llm_response = await try_invoke_with_retries(
                    model,
                    payload,
                    **_llm_retry_kwargs("Property value suggestion LLM"),
                )
                result[
                    "Other found in DB semantically relevant node property-values"
                ] = (
                    llm_response.content
                    if llm_response is not None
                    else "LLM call returned no response after retries."
                )
            except LLMInvocationError:
                raise
            except Exception as e:
                result[
                    "Other found in DB semantically relevant node property-values"
                ] = f"LLM call failed: {e}"

            return result

    return None  # No hallucination found


def match_hallucinated_labels(hallucinated_labels, all_db_labels):
    """
    For each hallucinated label, find the most similar existing DB label.

    Returns:
        List[Dict[str, str]]: [{"Likely hallucinated node label used in the query": ..., "Suggested node label found in the DB": ...}, ...]
    """
    return [
        {
            "Likely hallucinated node label used in the query (not found in DB)": label,
            "Suggested node label found in the DB": find_best_label(
                label, all_db_labels
            ),
        }
        for label in hallucinated_labels
    ]


def find_best_label(node_label: str, existing_labels: list[str]) -> str:
    match, score, _ = process.extractOne(node_label, existing_labels, scorer=fuzz.ratio)
    return match


class MemgraphDriver:
    def __init__(self):
        self.conn = mgclient.connect(
            host=_require_session_value("memgraph_host"),
            port=_require_session_value("memgraph_port"),
        )
        self.cursor = self.conn.cursor()

    async def execute(self, query: str):
        self.cursor.execute(query)
        return self.cursor.fetchall()


async def find_missing_node_labels(driver, node_labels):
    """
    For each node label in `node_labels`, checks if it exists in the database.
    Returns a list of missing labels, or None if all exist.

    Args:
        driver: An async Memgraph/Neo4j driver with `execute()` method returning raw tuples.
        node_labels (List[str]): List of node labels to check.

    Returns:
        Optional[List[str]]: List of missing labels, or None if all exist.
    """
    missing = []

    for label in node_labels:
        query = f"""
        OPTIONAL MATCH (n:`{label}`)
        WITH count(n) > 0 AS label_exists
        RETURN label_exists
        """
        result = await driver.execute(query)
        label_exists = result[0][0]  # access first tuple value
        if not label_exists:
            missing.append(label)

    return missing if missing else None


async def get_all_node_labels(driver):
    """
    Returns a list of all distinct node labels in the database.

    Args:
        driver: An async Memgraph/Neo4j driver with an `execute(query)` method.

    Returns:
        List[str]: All distinct node labels.
    """
    query = """
    MATCH (n)
    WITH DISTINCT labels(n) AS lbls
    UNWIND lbls AS label
    RETURN DISTINCT label
    """
    result = await driver.execute(query)
    return [row[0] for row in result]  # raw tuple access


@node("🔧 Validation module: Query entities checker")
async def check_query_entities(state: MySubgraphState):
    """
    Algorithmically check if query named entities exist in DB and if not propose similar existing ones
    closest wrt Levenstein distance.
    """
    if not state.extracted_entities:
        logger.warning("No extracted entities found in the state. Skipping validation.")
        return state

    driver = MemgraphDriver()

    # 1) Node labels: check if each node label really exist in the DB then if not find the best candidate.
    query_node_labels = state.extracted_entities["node_labels"]
    hallucinated_query_node_labels = await find_missing_node_labels(
        driver, query_node_labels
    )
    all_db_node_labels = await get_all_node_labels(driver)

    if hallucinated_query_node_labels is not None:
        logger.warning(
            f"The following node labels were not found in the database: {hallucinated_query_node_labels}"
        )

        hallucinated_node_labels = match_hallucinated_labels(
            hallucinated_query_node_labels, all_db_node_labels
        )
    else:
        hallucinated_node_labels = None
        logger.info("All node labels exist in the database.")

    #  hallucinates_node_labels = [
    #   {"hallucinated_node_label": "IfcSpacce", "likely_node_label": "IfcSpace"}
    # ]

    # 2) Node property values: check if each node property value exists in the DB.
    query_node_property_values = state.extracted_entities["node_property_values"]

    def property_name_value_to_dict(prop_and_value) -> dict:
        key = prop_and_value[0]
        value = None if prop_and_value[1] in [None, "None"] else prop_and_value[1]
        return {key: value}

    def extract_nested_key_value_pairs(data, prefix=""):
        flat = {}
        if not isinstance(data, dict):
            return flat  # skip invalid or non-dict input

        for k, v in data.items():
            full_key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                flat.update(extract_nested_key_value_pairs(v, full_key))
            else:
                flat[full_key] = v
        return flat

    def get_all_path_value_dict(label, property_name):
        """
        Get all possible values for a property across all nodes of this label in DB.
        """
        conn = None
        try:
            conn = mgclient.connect(
                host=_require_session_value("memgraph_host"),
                port=_require_session_value("memgraph_port"),
            )
            cursor = conn.cursor()
            cursor.execute(
                f"""
                MATCH (n:{_cypher_identifier(label)})
                WITH n.{_cypher_identifier(property_name)} AS value
                WHERE value IS NOT NULL
                RETURN value
                """
            )
            raw_values = [row[0] for row in cursor.fetchall()]
            return {property_name: normalize_property_candidates(raw_values)}
        except mgclient.DatabaseError as exc:
            logger.warning(
                "Could not fetch values for node property {}.{}: {}",
                label,
                property_name,
                exc,
            )
            return {property_name: []}
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception as exc:
                    logger.debug("Could not close Memgraph connection: {}", exc)

    node_properties_validation_results = []
    if query_node_property_values:
        for property_triple in query_node_property_values:
            node = property_triple[0]
            property_name = property_triple[1]
            property_value = property_triple[2]

            if _is_missing_property_value(property_value):
                continue

            if hallucinated_node_labels:
                node = next(
                    (
                        item["Suggested node label found in the DB"]
                        for item in hallucinated_node_labels
                        if item[
                            "Likely hallucinated node label used in the query (not found in DB)"
                        ]
                        == node
                    ),
                    node,
                )

            # ----
            # Compare extracted properties with existing ones in the DB for the corresponding node label:
            extracted_prop = property_name_value_to_dict(
                [property_name, property_value]
            )
            existing_prop_values = get_all_path_value_dict(
                node, property_name
            )  # extract all possible property values for this property name for this node label

            user_session = get_session()
            model = user_session.get(
                get_llm_nodes().by_label["Semantic search model"].model_key
            )

            # Core function call - analyze property hallucinations
            property_validation_res = await analyze_property_hallucination(
                extracted_prop, existing_prop_values, model
            )
            node_properties_validation_results.append(
                {"Node label: " + str(node): property_validation_res}
            ) if property_validation_res else None

    # 3) Pairwise relations - check if each pairwise relation exists in the DB and if not find the best candidate.

    def extract_pairwise_relationships_from_file(schema_path: str) -> List[str]:
        path = Path(schema_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Schema file not found: {schema_path}")

        with path.open("r", encoding="utf-8") as f:
            lines = f.readlines()

        relationships = [
            line.strip()[2:].strip() for line in lines if line.strip().startswith("- (")
        ]

        return relationships

    # Identify missing relationships and suggest alternatives
    def suggest_relationship_corrections(
        test_relationships: List[str],
        all_relationships: List[str],
        top_k: int = 2,
        threshold: float = 60.0,  # optional threshold
    ) -> List[Dict[str, Dict[str, List[Dict[str, float]]]]]:
        corrections = []

        for test_rel in test_relationships:
            if test_rel in all_relationships:
                continue

            matches = process.extract(
                test_rel, all_relationships, scorer=fuzz.ratio, limit=top_k
            )

            filtered = [
                {"Relation": match, "Levenstein similarity score": score}
                for match, score, _ in matches
                if score >= threshold
            ]

            corrections.append(
                {
                    "Likely hallucinated relationship": test_rel,
                    "Suggested relationships to use instead": filtered,
                }
            )

        return corrections

    if (
        "pairwise_relationships" in state.extracted_entities
    ):  # if LLM did not return this field
        pairwise_relationships = state.extracted_entities["pairwise_relationships"]
        relationship_schema_path = _require_session_value("relationship_schema_path")
        all_pairwise_relationships = extract_pairwise_relationships_from_file(
            relationship_schema_path
        )
        relationships_validation_results = suggest_relationship_corrections(
            pairwise_relationships, all_pairwise_relationships
        )
    else:
        pairwise_relationships = None
        relationships_validation_results = None

    label_validation_display = format_validation_result(
        hallucinated_node_labels,
        "all extracted node labels exist in the database.",
    )
    property_validation_display = format_validation_result(
        node_properties_validation_results,
        "no suspicious property values were found.",
    )
    relationship_validation_display = format_validation_result(
        relationships_validation_results,
        "all extracted relationships exist in the schema.",
    )

    print(
        Panel(
            f"Node labels validation result:\n{label_validation_display}"
            + f"\nNodes properties validation results:\n{property_validation_display}"
            + f"\nRelationships validation results:\n{relationship_validation_display}",
            title="🔧 Validation module: Query entities checker",
            title_align="left",
            expand=False,
        )
    )

    logger.info(f"Node labels validation result:\n {label_validation_display}\n")
    logger.info(
        f"Nodes properties validation results:\n {property_validation_display}\n"
    )
    logger.info(
        f"Relationships validation results:\n {relationship_validation_display}"
    )

    return MySubgraphState(
        query=state.query,
        node_labels_validation_res=hallucinated_node_labels,
        node_props_validation_res=node_properties_validation_results,
        relationships_validation_res=relationships_validation_results,
    )
