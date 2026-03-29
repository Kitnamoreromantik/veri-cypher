# Given train.json or test.json where data is mixed for all the graphs, we select only the specified graphs.
# This is useful for benchmarking or training on specific datasets.
# Also we can limit the number of items to a specified count.
 
import json
from pathlib import Path

# Configuration
INPUT_PATH = Path("data/benchmarks/CypherBench/ground_truth/train.json")

# Select one:
ALLOWED_GRAPHS = [
    # "art",
    # "biology",
    # "company",
    # "fictional_character",
    # "flight_accident",
    # "geography",
    # "movie",
    # "nba",
    # "politics",
    # "soccer",
    "terrorist_attack",
]

LIMIT = 150  # Set to None for no limit

# Auto-generate output path
stem = INPUT_PATH.stem
suffix = INPUT_PATH.suffix
graph_part = "_".join(ALLOWED_GRAPHS)
limit_part = f"_limit{LIMIT}" if LIMIT is not None else ""
output_name = f"{stem}_{graph_part}{limit_part}{suffix}"

# Create subdirectory: e.g., data/benchmarks/CypherBench/ground_truth/art/
subdir = INPUT_PATH.parent / ALLOWED_GRAPHS[0]
subdir.mkdir(parents=True, exist_ok=True)

# Final output path
OUTPUT_PATH = subdir / output_name

def filter_by_graph(input_path: Path, output_path: Path, allowed_graphs: list[str], limit: int | None = None):
    with input_path.open('r', encoding='utf-8') as f:
        data = json.load(f)

    filtered = []
    for item in data:
        if item.get("graph") not in allowed_graphs:
            continue
        filtered.append(item)

    if limit is not None:
        filtered = filtered[:limit]

    with output_path.open('w', encoding='utf-8') as f:
        json.dump(filtered, f, indent=2, ensure_ascii=False)

    print(f"Filtered {len(filtered)} items written to: {output_path}")

# Execute
filter_by_graph(INPUT_PATH, OUTPUT_PATH, ALLOWED_GRAPHS, LIMIT)
