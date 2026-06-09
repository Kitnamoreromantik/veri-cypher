import json
from typing import List, Dict


def calculate_accuracy(data: List[Dict]) -> float:
    """
    Calculate the accuracy as the percentage of correct answers (llm_verdict == 1).
    """
    if not data:
        return 0.0
    correct = sum(1 for item in data if item.get("llm_verdict") == 1)
    return correct / len(data) * 100


if __name__ == "__main__":
    json_path = "experimental_results/CypherBench/art/measured_single_LLM/art_limit150_answers_qwen-qwen3-coder_Giga_as_a_judge.json"

    with open(json_path, "r") as f:
        qa_data = json.load(f)

    accuracy = calculate_accuracy(qa_data)
    print(f"Accuracy: {accuracy:.2f}%")
