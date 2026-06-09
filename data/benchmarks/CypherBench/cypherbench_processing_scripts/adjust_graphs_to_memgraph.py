"""Convert CypherBench SimpleKG graph files to Memgraph-compatible JSON.

For each configured subject, this module reads the original SimpleKG JSON from
``graphs/simplekg/{subject}_simplekg.json`` and writes a flattened list of
nodes and relationships to
``graphs/simplekg/memgraph_adjusted/{subject}/{subject}_simplekg.json``.

The conversion removes the top-level schema, transforms entities into node
records by mapping ``eid`` to ``id`` and ``label`` to ``labels``, moves common
entity metadata into ``properties``, and transforms relations into relationship
records by mapping ``rid`` to ``id``, ``subj_id`` to ``start``, and ``obj_id``
to ``end``.

Run from the project root with:
uv run python data/benchmarks/CypherBench/cypherbench_processing_scripts/adjust_graphs_to_memgraph.py
"""

import json
from pathlib import Path
from tqdm import tqdm

subjects = [
    "art",
    "biology",
    "company",
    "fictional_character",
    "flight_accident",
    "geography",
    "movie",
    "nba",
    "politics",
    "soccer",
    "terrorist_attack"
    ]

def adapt_json(SUBJECT):
    input_path  = Path(f"data/benchmarks/CypherBench/cypherbench_original/graphs/simplekg/{SUBJECT}_simplekg.json")
    output_path = Path(f"data/benchmarks/CypherBench/cypherbench_original/graphs/simplekg/memgraph_adjusted/{SUBJECT}/{SUBJECT}_simplekg.json")

    # Create directories if they don't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Step 1: Remove "schema"
    data.pop("schema", None)

    # Step 2: Process entities into flat nodes
    adapted_items = []
    for entity in data.get("entities", []):
        adapted_entity = dict(entity)
        adapted_entity["id"] = adapted_entity.pop("eid")
        adapted_entity["type"] = "node"
        adapted_entity["labels"] = [adapted_entity.pop("label")]
        adapted_entity.pop("provenance", None)

        # Move aliases and description into properties
        props = adapted_entity.setdefault("properties", {})
        if "aliases" in adapted_entity:
            props["aliases"] = adapted_entity.pop("aliases")
        if "description" in adapted_entity:
            props["description"] = adapted_entity.pop("description")
        if "name" in adapted_entity:
            props["name"] = adapted_entity.pop("name")

        adapted_items.append(adapted_entity)

    # Step 3: Process relations into flat edges
    for relation in data.get("relations", []):
        adapted_relation = dict(relation)
        adapted_relation["id"] = adapted_relation.pop("rid")
        adapted_relation["start"] = adapted_relation.pop("subj_id")
        adapted_relation["end"] = adapted_relation.pop("obj_id")
        adapted_relation.pop("provenance", None)
        adapted_relation["type"] = "relationship"
        adapted_items.append(adapted_relation)

    # Step 4: Save flat list
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(adapted_items, f, indent=2, ensure_ascii=False)

    print(f"Adapted flat JSON written to: {output_path}")

for subject in tqdm(subjects, desc="Processing subjects"):
    adapt_json(subject)
