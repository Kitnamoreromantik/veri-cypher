# Central place that maps LangGraph nodes → model & schema
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional, Any

from pydantic import BaseModel, Field
from settings import (
    NODES_SCHEMA_PATH,
    RELATIONSHIP_SCHEMA_PATH,
    SYSTEM_PROMPT_QUERY_EVALUATOR_PATH,
    SYSTEM_PROMPT_QUERY_GENERATOR_PATH,
    SYSTEM_PROMPT_QUERY_INTERPRETER_PATH,
    USER_PROMPT_QUERY_EVALUATOR_PATH,
    SYSTEM_PROMPT_QUERY_EXTRACTOR_PATH,
    USER_PROMPT_QUERY_EXTRACTOR_PATH,
    SYSTEM_PROMPT_FIX_INSTRUCTOR_PATH,
    USER_PROMPT_FIX_INSTRUCTOR_PATH,
    SYSTEM_INSTRUCTIONS_AGGREGATOR_PATH,
    USER_INSTRUCTIONS_AGGREGATOR_PATH

)
from typing_extensions import Literal

MODEL_INDEX = 1
MODEL_LIST = [
    "openrouter:openai/gpt-4o-2024-11-20",        # 0
    "gigachat:GigaChat-2-Max",                    # 1
    "openrouter:qwen/qwen3-coder",           # 2
    "openrouter:qwen/qwen3-235b-a22b-2507:free",  # 3
    "openrouter:anthropic/claude-sonnet-4",       # 4
    "openrouter:google/gemini-2.5-pro",           # 5
    "openrouter:deepseek/deepseek-chat",          # 6
    "openrouter:deepseek/deepseek-r1",            # 7
    "openrouter:qwen/qwen3-coder" 
]


class QueryWithExplanation(BaseModel):
    """
    Structured output from the query generator agent in LangGraph.

    Fields:
        code (str): The full, executable Cypher query (no markdown or wrappers).
        code_explanation (str): A brief explanation of what the query does
            and why it was constructed that way.
    """

    code: str = Field(description="Complete, runnable Cypher query produced by the LLM (no wrappers or markdown).")
    code_explanation: str = Field(description="Concise explanation of the query’s intent, main clauses, and any assumptions.")


class Feedback(BaseModel):
    """
    Structured output from the Cypher query evaluator LLM agent.

    Fields:

        evaluation (Literal["Accept", "Incorrect", "Error or empty"]): 
            - 'Accept' if the query is correct and its outcome answers the user's question.
            - 'Incorrect' if the query runs but is logically flawed, irrelevant, or incomplete.
            - 'Error or empty' if the query fails to execute or returns no data.

        feedback (str): 
            - If evaluation is not 'Accept': explain the problem and how to fix or improve the query.
            - If 'Accept': briefly justify the decision.
    """

    evaluation: Literal["Accept", "Incorrect", "Error or empty"] = Field(
        description="Evaluate the query as either 'Accept', 'Incorrect', or 'Error or empty' depending on execution and logical validity."
    )

    feedback: str = Field(
        description="If not accepted, explain what's wrong and how to improve the query. "
                    "If accepted, briefly justify the verdict."
    )


class CypherNameExtraction(BaseModel):
    """
    Structured output for named entity and value extraction.

    Fields:

        node_labels (List[str]): All node labels used in the query. 
            Example: :Person, :Product -> ["Person", "Product"]

        node_property_values (List[Tuple[str, str, Optional[Any]]]): Nodes' properties used in the query,
            represented as (node_label, node_property_name, node_property_value or None). Supports nested properties (e.g., "details.name").
    """
    node_labels: List[str] = Field(
        description="All node labels used in the query (e.g., ['Person', 'Product'])."
    )

    node_property_values: List[Tuple[str, str, Optional[Any]]] = Field(
    default_factory=list,
    description=(
        "List of (node_label, node_property_name, node_property_value) triples.\n"
        "- Use None for node_property_value if not explicitly used in the query.\n"
        "- List may be empty if no properties are found.\n"
        "Examples: [('Person', 'name', 'Alice')]"
        )
    )

    # typed_relationships: List[Tuple[str, str, str, Optional[str], Optional[Any]]] = Field(
    #     default_factory=list,
    #     description=(
    #         "List of relationships as (source_label, relationship_type, target_label, "
    #         "relationship_property_name, relationship_property_value).\n"
    #         "- Use None for relationship_property_name and/or relationship_property_value if not explicitly specified.\n"
    #         "- List may be empty if no relationships are found.\n"
    #         "Examples:\n"
    #         "  [('User', 'LIKES', 'Product', None, None)]\n"
    #         "  [('Person', 'Friends with', 'Person', 'since', 2019)]\n"
    #         "  []"
    #     )
# )


class Judge(BaseModel):
    """
    Structured output from the LLM-as-a-Judge metric agent.

    Fields:
        score (Literal[0, 1]): 1 if the answer is correct, 0 otherwise.
        explanation (str): Brief justification of the score.
    """
    score:int = Field(description="Binary score: 1 for correct, 0 for incorrect.")
    explanation: str = Field(description="Short justification for the assigned score.")


@dataclass(frozen=True)
class Prompt:
    key: str  # must be the same as in prompt's .txt
    path: str


@dataclass(frozen=True)
class NodeLLM:
    model_key: str  # reference inside the code
    model_label: str  # to show outside
    choices: list[str]  # possible options of LLMs
    default_model_index: int = 0  # which LLM is pre-selected in Chainlit GUI
    output_schema: Prompt| None = None  # pydantic schema or None for structured output
    # Optional prompt templates
    sys_prompt: Prompt | None = None
    usr_prompt_template: Prompt| None = None
    data_schemas: list[Prompt] | None = None  # whether sys_prompt augmented with data schema


class LLMNodeRegistry:
    def __init__(self, nodes: list[NodeLLM]):
        self._nodes = nodes

    @property
    def all(self) -> list[NodeLLM]:
        return self._nodes

    @property
    def by_label(self) -> dict[str, NodeLLM]:
        return {spec.model_label: spec for spec in self._nodes}

    @property
    def by_key(self) -> dict[str, NodeLLM]:
        return {spec.model_key: spec for spec in self._nodes}


# Add / change entries according to the graph schema:
# Model names must follow the format 'LLM_vendor:API_name' e.g. 'gigachat:GigaChat-2-Max'
LLM_NODES = LLMNodeRegistry(
    [
        NodeLLM(
            model_key="query_gen_model",
            model_label="Generator model",
            choices=MODEL_LIST,
            default_model_index=MODEL_INDEX,
            output_schema=QueryWithExplanation,
            sys_prompt=Prompt(key="query_gen_sys_msg", path=SYSTEM_PROMPT_QUERY_GENERATOR_PATH),
            data_schemas=[
                Prompt(
                    key="graph_nodes_schema",  # must be the same as in prompt's .txt
                    path=NODES_SCHEMA_PATH,
                ),
                Prompt(
                    key="graph_edges_schema",
                    path=RELATIONSHIP_SCHEMA_PATH,
                ),
            ],
        ),

        # NodeLLM(
        #     model_key="query_gen_model_cb",
        #     model_label="Generator model CypherBench",
        #     choices=[
        #         "openrouter:openai/gpt-4o-2024-11-20",
        #         "gigachat:GigaChat-2-Max",
        #     ],
        #     default_model_index=MODEL_INDEX,
        #     output_schema=QueryWithExplanation,
        #     sys_prompt=Prompt(key="query_gen_sys_msg", path=SYSTEM_PROMPT_QUERY_GENERATOR_CYPHERBENCH_PATH),
        #     data_schemas=[
        #         Prompt(
        #             key="graph_schema",  # must be the same as in prompt's .txt
        #             path=GRAPH_SCHEMA_PATH,
        #         ),
        #     ],
        # ),

        NodeLLM(
            model_key="query_interp_model",
            model_label="Interpreter model",
            choices=MODEL_LIST,
            default_model_index=MODEL_INDEX,
            sys_prompt=Prompt(
                key="query_interp_sys_msg",
                path=SYSTEM_PROMPT_QUERY_INTERPRETER_PATH,
            ),
        ),

        NodeLLM(
            model_key="query_eval_model",
            model_label="Critic model",
            choices=MODEL_LIST,
            default_model_index=MODEL_INDEX,
            output_schema=Feedback,
            sys_prompt=Prompt(
                key="query_eval_sys_msg",
                path=SYSTEM_PROMPT_QUERY_EVALUATOR_PATH,
            ),
            usr_prompt_template=Prompt(
                key="query_eval_usr_msg_template",
                path=USER_PROMPT_QUERY_EVALUATOR_PATH,
            ),
        ),

        NodeLLM(
            model_key="query_extractor_model",
            model_label="Extractor model",
            choices=MODEL_LIST,
            default_model_index=MODEL_INDEX,
            # output_schema=CypherNameExtraction,
            sys_prompt=Prompt(
                key="query_extractor_sys_msg",
                path=SYSTEM_PROMPT_QUERY_EXTRACTOR_PATH,
            ),
            usr_prompt_template=Prompt(
                key="query_extractor_usr_msg_template",
                path=USER_PROMPT_QUERY_EXTRACTOR_PATH,
            ),
        ),

        NodeLLM(
            model_key="semantic_search_model",
            model_label="Semantic search model",
            choices=MODEL_LIST,
            default_model_index=MODEL_INDEX,
        ),

        NodeLLM(
            model_key="fix_instructor_model",
            model_label="Instructions generator",
            choices=MODEL_LIST,
            default_model_index=MODEL_INDEX,
            sys_prompt=Prompt(
                key="query_instructor_sys_msg",
                path=SYSTEM_PROMPT_FIX_INSTRUCTOR_PATH,
            ),
            usr_prompt_template=Prompt(
                key="query_instructor_usr_msg_template",
                path=USER_PROMPT_FIX_INSTRUCTOR_PATH,
            ),
        ),

        NodeLLM(
            model_key="aggregator_model",
            model_label="Instruction aggregator",
            choices=MODEL_LIST,
            default_model_index=MODEL_INDEX,
            sys_prompt=Prompt(
                key="instr_aggr_sys_msg",
                path=SYSTEM_INSTRUCTIONS_AGGREGATOR_PATH,
            ),
            usr_prompt_template=Prompt(
                key="instr_aggr_usr_msg_template",
                path=USER_INSTRUCTIONS_AGGREGATOR_PATH,
            ),
        ),
    ]
)

LLM_JUDGE = LLMNodeRegistry(
    [
        NodeLLM(
            model_key="llm_as_judge_metric_model",
            model_label="Judge model",
            choices=MODEL_LIST,
            default_model_index=MODEL_INDEX,  # Select the model you want
            output_schema=Judge,
        ), 
    ])