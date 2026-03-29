import json
from pathlib import Path
from tqdm import tqdm
from langchain.prompts import PromptTemplate
from langchain_core.messages import HumanMessage

from llm.registry import LLM_JUDGE
from utils.initialization_utils import initialize_llm_clients

INPUT_JSON_PATH = "experimental_results/CypherBench/art/art_limit150_answers_qwen_single_llm-qwen3-coder_20250802_032641.json"
OUPUT_JSON_PATH = "experimental_results/CypherBench/art/measured_single_LLM/art_limit150_answers_qwen-qwen3-coder_Giga_as_a_judge.json"

def setup_llm_judge(prompt_path: str = "app/llm/prompts/llm_as_a_judge_prompt.txt"):
    """
    Initializes the LLM Judge client and compiles the evaluation prompt template.

    Returns:
        model: The initialized LLM client for the judge.
        judge_prompt: LangChain PromptTemplate ready to format prompts.
    """
    # Initialize LLM clients
    settings = {
        llm_node.model_key: llm_node.choices[llm_node.default_model_index]
        for llm_node in LLM_JUDGE.all
    }
    print(f"Initializing LLM clients with settings: {settings}")
    llm_clients = initialize_llm_clients(LLM_JUDGE, settings)

    # Select the judge model
    model_key = LLM_JUDGE.by_label["Judge model"].model_key
    model = llm_clients.get(model_key)[0]

    # Load and compile prompt template
    with open(prompt_path, "r", encoding="utf-8") as f:
        base_prompt = f.read().strip()

    judge_prompt = PromptTemplate(
        input_variables=["task", "ground_truth", "predicted"],
        template=base_prompt
    )

    return model, judge_prompt


def judge_answer(question: str, ground_truth: str, predicted: str) -> tuple[str, str | None]:
    if predicted is None or predicted.strip() == "":
        return 0, None

    model, judge_prompt = setup_llm_judge()

    user_prompt = judge_prompt.format(
        task=question,
        ground_truth=ground_truth,
        predicted=predicted
    )

    for _ in range(3):
        try:
            payload = [HumanMessage(content=user_prompt)]
            response = model.invoke(payload)
            return response.score, response.explanation
        except Exception as e:
            print(f"Retrying due to error: {e}")

    # All retries failed
    return 0, "LLM judge failed after 3 attempts."

def evaluate_predictions(input_json_path: str, output_json_path: str):
    with open(input_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    skipped = 0
    for example in tqdm(data, desc="Evaluating"):
        # if not example.get("predicted_answer"):
        #     print(f"Skipping example without prediction (likely the LLM error): {example['question']}")
        #     continue

        # ---- skip here ------------------------------------------------------
        if example.get("predicted_answer") == "Max re-run attempts achieved":
            skipped += 1
            continue
        # ---------------------------------------------------------------------

        llm_verdict = judge_answer(
            question=example["question"],
            ground_truth=example["expected_answer"],
            predicted=example.get("predicted_answer")
        )

        results.append({
            "question": example["question"],
            "expected_answer": example["expected_answer"],
            "predicted_answer": example.get("predicted_answer",""),
            "expected_code": example.get("expected_code", ""),
            "predicted_code": example.get("predicted_code", ""),
            "llm_verdict": llm_verdict[0],
            "llm_verdict_comment": llm_verdict[1],
        })

        # print(f"Ground truth: {example["expected_answer"]}")
        # print(f"Prediction: {example.get("predicted_answer")}")
        # print(f"LLM verdict: {llm_verdict[0]}")
        # print(f"Feedback: {llm_verdict[1]}\n")

    print(f"Skipped likely due to LLM API fail: {skipped}") 

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    
# Entry point
if __name__ == "__main__":
    evaluate_predictions(
        input_json_path=Path(INPUT_JSON_PATH),
        output_json_path=Path(OUPUT_JSON_PATH)
    )
