"""LLM registry for the graph.
This module declares which LLM-backed nodes exist in the graph and which
prompts, graph schemas, and structured-outputs they use.

Reusable registry dataclasses live in `llm.registry_types` and Pydantic output
schemas live in `llm.output_schemas`; they are re-exported here to preserve the
existing `from llm.registry import ...` import surface.
"""

from __future__ import annotations

from experiment_config import GraphConfig, PromptPaths
from llm.output_schemas import (
    CypherNameExtraction,
    Feedback,
    Judge,
    QueryWithExplanation,
)
from llm.registry_types import LLMNodeRegistry, NodeLLM, Prompt


def build_llm_nodes(
    graph: GraphConfig,
    prompts: PromptPaths,
    default_model: str,
    workflow: str,
) -> LLMNodeRegistry:
    """Build the LLM node registry for the active experiment case."""
    node_by_key = {
        "query_gen_model": NodeLLM(
            model_key="query_gen_model",
            model_label="Generator model",
            default_model=default_model,
            output_schema=QueryWithExplanation,
            sys_prompt=Prompt(
                key="query_gen_sys_msg", path=prompts.query_generator_system
            ),
            data_schemas=[
                Prompt(
                    key="graph_nodes_schema",
                    path=graph.nodes_schema_path,
                ),
                Prompt(
                    key="graph_edges_schema",
                    path=graph.relationships_schema_path,
                ),
            ],
        ),
        "query_interp_model": NodeLLM(
            model_key="query_interp_model",
            model_label="Interpreter model",
            default_model=default_model,
            sys_prompt=Prompt(
                key="query_interp_sys_msg",
                path=prompts.query_interpreter_system,
            ),
        ),
        "query_eval_model": NodeLLM(
            model_key="query_eval_model",
            model_label="Critic model",
            default_model=default_model,
            output_schema=Feedback,
            sys_prompt=Prompt(
                key="query_eval_sys_msg",
                path=prompts.query_evaluator_system,
            ),
            usr_prompt_template=Prompt(
                key="query_eval_usr_msg_template",
                path=prompts.query_evaluator_user,
            ),
        ),
        "query_extractor_model": NodeLLM(
            model_key="query_extractor_model",
            model_label="Extractor model",
            default_model=default_model,
            # output_schema=CypherNameExtraction,
            sys_prompt=Prompt(
                key="query_extractor_sys_msg",
                path=prompts.query_extractor_system,
            ),
            usr_prompt_template=Prompt(
                key="query_extractor_usr_msg_template",
                path=prompts.query_extractor_user,
            ),
        ),
        "semantic_search_model": NodeLLM(
            model_key="semantic_search_model",
            model_label="Semantic search model",
            default_model=default_model,
        ),
        "fix_instructor_model": NodeLLM(
            model_key="fix_instructor_model",
            model_label="Instructions generator",
            default_model=default_model,
            sys_prompt=Prompt(
                key="query_instructor_sys_msg",
                path=prompts.fix_instructor_system,
            ),
            usr_prompt_template=Prompt(
                key="query_instructor_usr_msg_template",
                path=prompts.fix_instructor_user,
            ),
        ),
        "aggregator_model": NodeLLM(
            model_key="aggregator_model",
            model_label="Instruction aggregator",
            default_model=default_model,
            sys_prompt=Prompt(
                key="instr_aggr_sys_msg",
                path=prompts.instructions_aggregator_system,
            ),
            usr_prompt_template=Prompt(
                key="instr_aggr_usr_msg_template",
                path=prompts.instructions_aggregator_user,
            ),
        ),
    }
    workflow_nodes = {
        "single_llm": [
            "query_gen_model",
        ],
        "veri_cypher": [
            "query_gen_model",
            "query_eval_model",
            "query_extractor_model",
            "semantic_search_model",
            "fix_instructor_model",
            "aggregator_model",
        ],
        "veri_cypher_no_entity_check": [
            "query_gen_model",
            "query_eval_model",
        ],
    }
    try:
        node_keys = workflow_nodes[workflow]
    except KeyError as err:
        supported_workflows = ", ".join(sorted(workflow_nodes))
        raise ValueError(
            f"Unsupported LLM node workflow: {workflow!r}. "
            f"Supported values: {supported_workflows}."
        ) from err

    return LLMNodeRegistry([node_by_key[key] for key in node_keys])


LLM_JUDGE = LLMNodeRegistry(
    [
        NodeLLM(
            model_key="llm_as_judge_metric_model",
            model_label="Judge model",
            output_schema=Judge,
        ),
    ]
)


__all__ = [
    "CypherNameExtraction",
    "Feedback",
    "Judge",
    "LLMNodeRegistry",
    "LLM_JUDGE",
    "NodeLLM",
    "Prompt",
    "QueryWithExplanation",
    "build_llm_nodes",
]
