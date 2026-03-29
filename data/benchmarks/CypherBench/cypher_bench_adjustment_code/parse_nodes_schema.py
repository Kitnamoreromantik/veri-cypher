import json
import random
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

def _flatten_dict(d, parent_key='', sep='.'):
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)

def parse_nodes_schema_from_json(subject: str, max_examples: int = 1) -> Path:

    input_path = Path(f"data/benchmarks/CypherBench/graphs/simplekg/memgraph_adjusted/{subject}/{subject}_simplekg.json") # check correctness
    output_dir = Path(f"data/benchmarks/CypherBench/graphs/schemas/memgraph_parsed_schemas/{subject}")
    output_dir.mkdir(parents=True, exist_ok=True)  

    out_path = output_dir / f"{subject}_nodes_schema_llm.txt"

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Schema storage: label -> property -> subproperty -> value examples
    nodes_schema = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    exclude_props = {"id", "labels", "type", "name"}

    for item in data:
        if item.get("type") != "node":
            continue

        label = item.get("labels", ["UNLABELED"])[0]
        flat_data = _flatten_dict(item)

        for prop, val in flat_data.items():
            if prop in exclude_props:
                continue
            if isinstance(val, float):
                val = round(val, 2)
            if '.' in prop:
                parent, child = prop.split('.', 1)
            else:
                parent, child = prop, None
            nodes_schema[label][parent][child].add(str(val))

    # Format output lines
    lines = []
    lines.append("Each node type includes properties hierarchy divided by '.' and sampled examples of each property values.\n")

    for label, parent_dict in sorted(nodes_schema.items()):
        lines.append(f"Node Type: {label}")
        lines.append("Properties:")
        for parent, children in sorted(parent_dict.items()):
            for child, vals in sorted(children.items()):
                # Build full property name
                if child is None:
                    full_prop = parent
                else:
                    full_prop = f"{parent}.{child}"
                # Remove leading 'properties.' if present
                if full_prop.startswith("properties."):
                    full_prop = full_prop[len("properties."):]
                examples = random.sample(list(vals), min(len(vals), max_examples))
                clean = str(examples).translate(str.maketrans('', '', "[]'"))
                lines.append(f"\t.{full_prop}: {clean}")
            else:
                examples = random.sample(list(children[None]), min(len(children[None]), max_examples))
                clean = str(examples).translate(str.maketrans('', '', "[]'"))
                lines.append(f"\t.{parent}: {clean}")
        lines.append("")

    # Save schema
    with out_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return out_path

if __name__ == "__main__":
    for subject in tqdm(subjects, desc="Processing subjects"):
        parse_nodes_schema_from_json(subject)
