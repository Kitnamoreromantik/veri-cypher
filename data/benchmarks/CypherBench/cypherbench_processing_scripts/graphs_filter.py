# Given train.json or test.json where data is mixed for all the graphs, select
# each specified graph into its own file. This is useful for benchmarking or
# training on specific datasets. We can also limit each graph to a specified
# number of items.

# uv run python data/benchmarks/CypherBench/cypherbench_processing_scripts/graphs_filter.py
 
import json
from pathlib import Path

# Configuration
INPUT_PATH = Path("data/benchmarks/CypherBench/cypherbench_original/test.json")
OUTPUT_BASE_DIR = Path("data/benchmarks/CypherBench/ground_truth_test")


ALLOWED_GRAPHS = [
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
    "terrorist_attack",
]

LIMIT = 150  # Set to None for no limit
# LIMIT = None

def filter_by_graph(data: list[dict], graph: str, limit: int | None = None) -> list[dict]:
    filtered = [item for item in data if item.get("graph") == graph]
    if limit is not None:
        filtered = filtered[:limit]
    return filtered

def output_path_for_graph(graph: str, limit: int | None = None) -> Path:
    suffix = f"_limit{limit}" if limit is not None else ""
    return OUTPUT_BASE_DIR / graph / f"{graph}{suffix}.json"

def filter_graphs(input_path: Path, allowed_graphs: list[str], limit: int | None = None):
    with input_path.open('r', encoding='utf-8') as f:
        data = json.load(f)

    existing_graphs = {item.get("graph") for item in data}

    for graph in allowed_graphs:
        if graph not in existing_graphs:
            print(f"Skipping {graph}: graph name not found in {input_path}")
            continue

        filtered = filter_by_graph(data, graph, limit)

        output_path = output_path_for_graph(graph, limit)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open('w', encoding='utf-8') as f:
            json.dump(filtered, f, indent=2, ensure_ascii=False)

        print(f"Filtered {len(filtered)} {graph} items written to: {output_path}")

if __name__ == "__main__":
    filter_graphs(INPUT_PATH, ALLOWED_GRAPHS, LIMIT)
