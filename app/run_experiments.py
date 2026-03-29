import asyncio
from llm import registry

# MATCH (s:IfcSpace) WHERE toLower(s.Name) CONTAINS 'laundry' OR ... RETURN count(s) > 0 &
# No, the database contains no space identified as a Laundry.

# SELECT SETUP:
# from main import run_benchmark
from main_single_llm_setup import run_benchmark

from tqdm import tqdm

INPUT = "data/benchmarks/CypherBench/ground_truth/art/art_limit150.json"
OUTPUT = "experimental_results/CypherBench/art/art_limit150_answers_qwen_single_llm"
DATA = "art"

# INPUT = "data/benchmarks/CypherBench/ground_truth/flight_accident/flight_accident_limit150.json"
# OUTPUT = "experimental_results/CypherBench/flight_accident_single_LLM"
# DATA = "flight_accident"
# REPLACE DB SCHEMAS AT SETTINGS!!

MODEL_DICT = {
    # 9: "openrouter:google/gemini-2.5-flash",
    8: "openrouter:qwen/qwen3-coder",
    # 4: "openrouter:anthropic/claude-sonnet-4", # $3/M input tokens - $15/M output token
    # 0: "openrouter:openai/gpt-4o-2024-11-20",  # $2.50/M input tokens - $10/M output tokens
    # 1: "gigachat:GigaChat-2-Max",
    # 3: "qwen/qwen3-235b-a22b-thinking-2507",
    # 5: "openrouter:google/gemini-2.5-pro",  # $1.25/M input tokens - $10/M output tokens
    # # 6: "openrouter:deepseek/deepseek-chat",  # $0.272/M input tokens - $0.272/M output tokens
    # 7: "openrouter:deepseek/deepseek-r1",
}

async def run_experiments():
    for model_index in tqdm(MODEL_DICT.keys(), desc="Running experiments"):
        model_name = MODEL_DICT[model_index].split("/")[-1]

        tqdm.write(f"\nRunning experiment: {DATA}-{model_name}")
        registry.MODEL_INDEX = model_index

        INPUT_DATA_PATH = INPUT
        OUTPUT_RESULTS_PATH = OUTPUT + "-" + model_name + '.json'

        await run_benchmark(INPUT_DATA_PATH, OUTPUT_RESULTS_PATH, model_index)

if __name__ == "__main__":
    asyncio.run(run_experiments())
