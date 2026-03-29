DEBUG_MODE = False
MAX_QUERY_GENERATION_ATTEMPTS = 3

MODEL_INDEX = 1
    # 0: "openrouter:openai/gpt-4o-2024-11-20",  # $2.50/M input tokens - $10/M output tokens
    # 1: "gigachat:GigaChat-2-Max",
    # 2: "openrouter:qwen/qwen3-coder:free",
    # 3: "openrouter:qwen/qwen3-235b-a22b-2507:free",
    # 4: "openrouter:anthropic/claude-sonnet-4", # $3/M input tokens - $15/M output token
    # 5: "openrouter:google/gemini-2.5-pro",  # $1.25/M input tokens - $10/M output tokens
    # 6: "openrouter:deepseek/deepseek-chat",  # $0.272/M input tokens - $0.272/M output tokens
    # 7: "openrouter:deepseek/deepseek-r1",


# --------------------------------------------------------------------------------------------
# Paths to the graph schemas and GT:

# IFC Sample House
# ---
# IFC Sample House schema:
# RELATIONSHIP_SCHEMA_PATH = "data/benchmarks/IfcSampleHouse/parsed_for_memgraph/ifc_relationships_schema_llm.txt"
# NODES_SCHEMA_PATH = "data/benchmarks/IfcSampleHouse/parsed_for_memgraph/ifc_nodes_schema_llm.txt"

# IFC Sample House ground truth:
# INPUT_DATA_PATH = "data/benchmarks/SampleHouseQuestions.json"
# OUTPUT_RESULTS_PATH = "data/benchmarks/results/with_validator/gpt4o/SampleSouseAnswers.json"


# CypherBench

# SCHEMAS:
RELATIONSHIP_SCHEMA_PATH = "data/benchmarks/CypherBench/graphs/schemas/memgraph_parsed_schemas/art/art_relationships_schema_llm.txt"
NODES_SCHEMA_PATH = "data/benchmarks/CypherBench/graphs/schemas/memgraph_parsed_schemas/art/art_nodes_schema_llm.txt"

# # GROUND TRUTHS: (NOT USED in EXP)
INPUT_DATA_PATH = "data/benchmarks/CypherBench/ground_truth/flight_accident/flight_accident_limit150.json"
OUTPUT_RESULTS_PATH = "experimental_results/CypherBench/flight_accident/flight_accident_limit150_answers"

# --------------------------------------------------------------------------------------------

# Prompts:
SYSTEM_PROMPT_QUERY_GENERATOR_PATH = "app/llm/prompts/sys_query_generator.txt"
SYSTEM_PROMPT_QUERY_GENERATOR_CYPHERBENCH_PATH = "app/llm/prompts/sys_query_generator_cypherbench.txt"

SYSTEM_PROMPT_QUERY_EVALUATOR_PATH = "app/llm/prompts/sys_query_evaluator.txt"
USER_PROMPT_QUERY_EVALUATOR_PATH = "app/llm/prompts/usr_query_evaluator.txt"

SYSTEM_PROMPT_QUERY_INTERPRETER_PATH = "app/llm/prompts/sys_query_explainer.txt"

SYSTEM_PROMPT_QUERY_EXTRACTOR_PATH = "app/llm/prompts/validation_module/sys_query_entities_extractor.txt"
USER_PROMPT_QUERY_EXTRACTOR_PATH = "app/llm/prompts/validation_module/usr_query_entities_extractor.txt"

USER_PROMPT_FIX_INSTRUCTOR_PATH =  "app/llm/prompts/validation_module/usr_fix_instructor.txt"
SYSTEM_PROMPT_FIX_INSTRUCTOR_PATH = "app/llm/prompts/validation_module/sys_fix_instructor.txt"

SYSTEM_INSTRUCTIONS_AGGREGATOR_PATH = "app/llm/prompts/sys_instructions_aggregator.txt"
USER_INSTRUCTIONS_AGGREGATOR_PATH = "app/llm/prompts/usr_instructions_aggregator.txt"
