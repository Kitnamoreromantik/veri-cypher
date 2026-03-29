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

import mgclient

from langchain_core.messages import HumanMessage, SystemMessage
from llm.registry import LLM_NODES
from utils.logger import logger, dump_pretty_json, recursive_serialize
from utils.session import get_session
from rapidfuzz import process, fuzz

from .base import node
from ..states.state import MySubgraphState

from rapidfuzz import process, fuzz
from typing import Dict, Any, Optional, List, Tuple
from utils.code_parse import try_invoke_with_retries

from settings import RELATIONSHIP_SCHEMA_PATH
from pathlib import Path

from rich import print
from rich.panel import Panel


async def analyze_property_hallucination(extracted_prop: Dict[str, Any],
                                         existing_props: Dict[str, Any],
                                         model,
                                         top_k: int = 3,
                                         similarity_threshold: int = 70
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
    candidates = existing_props[key]
    result: Dict[str, Any] = {"Validated node property used in the query": value}

    if value not in candidates:
        # Step 1: Fuzzy top-k suggestions
        fuzzy_matches: List[Tuple[str, int, Any]] = process.extract(
            value, candidates, scorer=fuzz.ratio, limit=top_k
        )
        fuzzy_matches = [m for m in fuzzy_matches if m[1] >= similarity_threshold]
        result["Suggested node property corrections"] = [
            {"Property": match, "Levenstein similarity score": score} for match, score, _ in fuzzy_matches
        ]

        # Step 2: Semantic suggestions from LLM
        if len(str(candidates)) > 10000:
            result["Other found semantically relevant property suggestions"] = f"Too many candidates - no suggestions made."

        prompt = f"""The property `{value}` was extracted from a user query but doesn't exist in the current schema.
                From the existing properties and their values: \n PROPERTIES {str(candidates)} \n select up to 3 semantically relevant alternatives to `{value}`.
                Return your answer as list of strings only, like:
                [suggested_prop_1, suggested_prop_2, suggested_prop_3]
                If no relevant suggestions can be made, return an empty list: []
                Do not include explanations or formatting.
                Do not invent non-existing properties. ONLY select from existing PROPERTIES given above.
                Do not use \\ or any other formatting in the answer.
                """
        payload = [{"role": "user", "content": prompt}]
        try:
            llm_response = await try_invoke_with_retries(model, payload)
            result["Other found semantically relevant property suggestions"] = llm_response.content
        except Exception as e:
            result["Other found semantically relevant property suggestions"] = f"LLM call failed: {e}"

        # result["relevant_properties"] = [{k: existing_props[k]} for k in candidates] 
        return result
    
    else:
        return None

    # Key exists so check its value - might be a risk of filtering over hallucainated values.
    existing_value = candidates
    if isinstance(value, str) and isinstance(existing_value, str) and value.lower() != existing_value.lower():

        # Fuzzy match on values
        val_score = fuzz.ratio(value, existing_value)
        if val_score < similarity_threshold:
            result.update({
                "Existing in DB node property value": existing_value,
                "Likely hallucinated property value used in the query": value,
                "Suggested property value": existing_value,
                # "value_similarity_score": val_score,
            })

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
                llm_response = await try_invoke_with_retries(model, payload)
                result["Other found in DB semantically relevant node property-values"] = llm_response.content
            except Exception as e:
                result["Other found in DB semantically relevant node property-values"] = f"LLM call failed: {e}"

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
            "Suggested node label found in the DB": find_best_label(label, all_db_labels)
        }
        for label in hallucinated_labels
    ]


def find_best_label(node_label: str, existing_labels: list[str]) -> str:
    match, score, _ = process.extractOne(node_label, existing_labels, scorer=fuzz.ratio)
    return match

class MemgraphDriver:
    def __init__(self):
        self.conn = mgclient.connect(host="127.0.0.1", port=7687)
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
    hallucinated_query_node_labels = await find_missing_node_labels(driver, query_node_labels)
    all_db_node_labels = await get_all_node_labels(driver)

    if hallucinated_query_node_labels is not None:
        logger.warning(f"The following node labels were not found in the database: {hallucinated_query_node_labels}")
        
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
        conn = mgclient.connect(host="127.0.0.1", port=7687)
        cursor = conn.cursor()
        cursor.execute(f"MATCH (n:{label}) RETURN DISTINCT n.{property_name} AS value ORDER BY value")

        merged = {property_name: []}
        for row in cursor.fetchall():
            props = row[0]  # now guaranteed to be a dict
            merged[property_name].append(props)

        return merged
    
    node_properties_validation_results = []
    if query_node_property_values:
        for property_triple in query_node_property_values:
            node = property_triple[0]
            property_name = property_triple[1]
            property_value = property_triple[2]

            if not property_value:
                continue

            if hallucinated_node_labels:
                node = next((item["Suggested node label found in the DB"] for item 
                            in hallucinated_node_labels 
                            if item["Likely hallucinated node label used in the query (not found in DB)"] == node), node)
                
            # ----
            # Compare extracted properties with existing ones in the DB for the corresponding node label:
            extracted_prop = property_name_value_to_dict([property_name, property_value])
            existing_prop_values = get_all_path_value_dict(node, property_name)  # extract all possible property values for this property name for this node label

            user_session = get_session()
            model = user_session.get(LLM_NODES.by_label["Semantic search model"].model_key)

            # Core function call - analyze property hallucinations
            property_validation_res = await analyze_property_hallucination(extracted_prop, existing_prop_values, model)
            node_properties_validation_results.append({"Node label: " + str(node): property_validation_res}) if property_validation_res else None


    # 3) Pairwise relations - check if each pairwise relation exists in the DB and if not find the best candidate.

    def extract_pairwise_relationships_from_file(schema_path: str) -> List[str]:
        path = Path(schema_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Schema file not found: {schema_path}")

        with path.open("r", encoding="utf-8") as f:
            lines = f.readlines()

        relationships = [
            line.strip()[2:].strip()
            for line in lines
            if line.strip().startswith("- (")
        ]

        return relationships
    
    # Identify missing relationships and suggest alternatives
    def suggest_relationship_corrections(
            test_relationships: List[str],
            all_relationships: List[str],
            top_k: int = 2,
            threshold: float = 60.0  # optional threshold
            ) -> List[Dict[str, Dict[str, List[Dict[str, float]]]]]:
        corrections = []

        for test_rel in test_relationships:
            if test_rel in all_relationships:
                continue

            matches = process.extract(
                test_rel,
                all_relationships,
                scorer=fuzz.ratio,
                limit=top_k
            )

            filtered = [
                {
                    "Relation": match,
                    "Levenstein similarity score": score
                }
                for match, score, _ in matches
                if score >= threshold
            ]

            corrections.append({
                "Likely hallucinated relationship": test_rel,
                "Suggested relationships to use instead": filtered
            })

        return corrections
    
    if "pairwise_relationships" in state.extracted_entities: # if LLM did not return this field
        pairwise_relationships = state.extracted_entities["pairwise_relationships"]
        all_pairwise_relationships = extract_pairwise_relationships_from_file(RELATIONSHIP_SCHEMA_PATH)
        relationships_validation_results = suggest_relationship_corrections(pairwise_relationships, all_pairwise_relationships)
    else:
        pairwise_relationships = None
        relationships_validation_results = None


    print(Panel(
        f"Node labels validation result:\n{dump_pretty_json(hallucinated_node_labels)}"+
        f"\nNodes properties validation results:\n{dump_pretty_json(node_properties_validation_results)}"+
        f"\nRelationships validation results:\n{dump_pretty_json(relationships_validation_results)}", 
        title="🔧 Validation module: Query entities checker", 
        title_align="left", 
        expand=False)
    )

    logger.info(f"Node labels validation result:\n {dump_pretty_json(hallucinated_node_labels)}\n")
    logger.info(f"Nodes properties validation results:\n {dump_pretty_json(node_properties_validation_results)}\n")
    logger.info(f"Nodes properties validation results:\n {dump_pretty_json(relationships_validation_results)}")

    return MySubgraphState(
        query=state.query,
        node_labels_validation_res = hallucinated_node_labels,
        node_props_validation_res = node_properties_validation_results,
        relationships_validation_res = relationships_validation_results,
    )
