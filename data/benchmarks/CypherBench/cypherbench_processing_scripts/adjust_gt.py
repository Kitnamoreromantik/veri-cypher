# uv run python data/benchmarks/CypherBench/cypherbench_processing_scripts/adjust_gt.py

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

BASE_DIR = Path("data/benchmarks/CypherBench/ground_truth_test")

def standardize_keys(entry: dict) -> dict:
    # Rename keys if they exist
    if "nl_question" in entry:
        entry["question"] = entry.pop("nl_question")
    if "answer_json" in entry:
        entry["answer"] = entry.pop("answer_json")
    if "gold_cypher" in entry:
        entry["code"] = entry.pop("gold_cypher")
    return entry

def process_subject(subject: str):
    subject_dir = BASE_DIR / subject
    if not subject_dir.exists():
        print(f"Skipping {subject}: directory not found.")
        return

    for json_file in subject_dir.glob("*.json"):
        try:
            with json_file.open("r", encoding="utf-8") as f:
                data = json.load(f)

            # Standardize each entry (handle list of dicts or single dict)
            if isinstance(data, list):
                updated = [standardize_keys(entry) for entry in data]
            elif isinstance(data, dict):
                updated = standardize_keys(data)
            else:
                print(f"Unexpected format in {json_file}")
                continue

            with json_file.open("w", encoding="utf-8") as f:
                json.dump(updated, f, indent=2, ensure_ascii=False)

            print(f"✅ Updated: {json_file}")
        except Exception as e:
            print(f"❌ Error processing {json_file}: {e}")


if __name__ == "__main__":
    for subject in tqdm(subjects, desc="Processing subjects"):
        print(f"Processing subject: {subject}")
        process_subject(subject)