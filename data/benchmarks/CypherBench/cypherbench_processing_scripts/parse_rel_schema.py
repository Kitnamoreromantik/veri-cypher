import json
from pathlib import Path
from collections import defaultdict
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


def parse_relationships_schema(subject) -> Path:

    input_path = Path(f"data/benchmarks/CypherBench/graphs/simplekg/memgraph_adjusted/{subject}/{subject}_simplekg.json") # check correctness
    output_dir = Path(f"data/benchmarks/CypherBench/graphs/schemas/memgraph_parsed_schemas/{subject}")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{subject}_relationships_schema_llm.txt"

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rel_map = defaultdict(set)

    for item in data:
        if item.get("type") != "relationship":
            continue

        label = item.get("label")
        start_id = item.get("start", "")
        end_id = item.get("end", "")

        # Extract entity types from "Entity#ID" format
        start = start_id.split("#")[0] if "#" in start_id else None
        end = end_id.split("#")[0] if "#" in end_id else None

        if not all([label, start, end]):
            continue

        rel_map[label].add((start, end))

    # Format output
    lines = []
    for rel_type in sorted(rel_map):
        lines.append(f"Type: {rel_type}")
        for start, end in sorted(rel_map[rel_type]):
            lines.append(f"  - (:{start})-[:{rel_type}]->(:{end})")
        lines.append("")

    # Write to file
    output_path = output_dir / f"{subject}_relationships_schema_llm.txt"
    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))



for subject in tqdm(subjects, desc="Processing subjects"):
    parse_relationships_schema(subject)