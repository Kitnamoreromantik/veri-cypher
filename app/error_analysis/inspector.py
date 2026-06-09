"""LLM-backed second-pass inspector for semantic error labels."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from tqdm import tqdm

from error_analysis.analyzer import compact_json, resolve_final_labels
from error_analysis.models import ExampleAnalysis, GraphSchema
from error_analysis.schema import format_schema_for_prompt
from error_analysis.taxonomy import parse_labels, sort_labels
from llm.output_schemas import ErrorInspection
from llm.registry_types import LLMNodeRegistry, NodeLLM, Prompt
from utils.code import try_invoke_with_retries
from utils.initialization import initialize_llm_clients, initialize_prompts

# DEFAULT_INSPECTOR_MODEL = "openrouter:anthropic/claude-opus-4.6"
DEFAULT_INSPECTOR_MODEL = "openrouter:deepseek/deepseek-v4-flash"
PROMPT_DIR = Path(__file__).resolve().parents[1] / "llm" / "prompts"
MODEL_KEY = "error_inspector_model"
MODEL_LABEL = "Error inspector"


def build_inspector_registry(model_id: str) -> LLMNodeRegistry:
    return LLMNodeRegistry(
        [
            NodeLLM(
                model_key=MODEL_KEY,
                model_label=MODEL_LABEL,
                default_model=model_id,
                output_schema=ErrorInspection,
                sys_prompt=Prompt(
                    key="error_inspector_sys_msg",
                    path=str(PROMPT_DIR / "error_analysis_inspector_system.txt"),
                ),
                usr_prompt_template=Prompt(
                    key="error_inspector_usr_msg_template",
                    path=str(PROMPT_DIR / "error_analysis_inspector_user.txt"),
                ),
            )
        ]
    )


def build_inspector_runtime(model_id: str) -> tuple[Any, str, Any]:
    """Build the structured-output LLM and prompts using existing utilities."""
    registry = build_inspector_registry(model_id)
    clients = initialize_llm_clients(registry, {MODEL_KEY: model_id})
    prompts = initialize_prompts(registry)
    model, _ = clients[MODEL_KEY]
    return (
        model,
        prompts["error_inspector_sys_msg"],
        prompts["error_inspector_usr_msg_template"],
    )


async def inspect_analyses(
    analyses: list[ExampleAnalysis],
    *,
    schemas_by_graph: dict[str, GraphSchema],
    model_id: str = DEFAULT_INSPECTOR_MODEL,
    max_examples: int | None = None,
    timeout_seconds: int = 120,
    max_retries: int = 3,
    use_candidates_as_labels: bool = False,
) -> list[ExampleAnalysis]:
    model, system_prompt, user_prompt_template = build_inspector_runtime(model_id)
    inspected: list[ExampleAnalysis] = []
    targets_seen = 0

    for analysis in tqdm(analyses, desc="LLM error inspector"):
        if not should_inspect(analysis):
            inspected.append(analysis)
            continue
        if max_examples is not None and targets_seen >= max_examples:
            inspected.append(analysis)
            continue
        targets_seen += 1

        schema = schemas_by_graph.get(analysis.graph or "")
        updated = await inspect_one(
            analysis,
            schema=schema,
            model=model,
            system_prompt=system_prompt,
            user_prompt_template=user_prompt_template,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            use_candidates_as_labels=use_candidates_as_labels,
        )
        inspected.append(updated)
    return inspected


def inspect_analyses_sync(
    analyses: list[ExampleAnalysis],
    *,
    schemas_by_graph: dict[str, GraphSchema],
    model_id: str = DEFAULT_INSPECTOR_MODEL,
    max_examples: int | None = None,
    timeout_seconds: int = 120,
    max_retries: int = 3,
    use_candidates_as_labels: bool = False,
) -> list[ExampleAnalysis]:
    return asyncio.run(
        inspect_analyses(
            analyses,
            schemas_by_graph=schemas_by_graph,
            model_id=model_id,
            max_examples=max_examples,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            use_candidates_as_labels=use_candidates_as_labels,
        )
    )


def should_inspect(analysis: ExampleAnalysis) -> bool:
    if analysis.correct:
        return False
    if analysis.manual_labels:
        return False
    if analysis.inspector_labels or analysis.inspector_error:
        return False
    return bool(analysis.candidate_labels) or not analysis.labels


async def inspect_one(
    analysis: ExampleAnalysis,
    *,
    schema: GraphSchema | None,
    model: Any,
    system_prompt: str,
    user_prompt_template: Any,
    timeout_seconds: int,
    max_retries: int,
    use_candidates_as_labels: bool,
) -> ExampleAnalysis:
    user_prompt = user_prompt_template.format(
        graph_schema=format_schema_for_prompt(schema),
        question=analysis.question or "",
        expected_code=analysis.expected_code or "",
        predicted_code=analysis.predicted_code or "",
        expected_answer=compact_json(analysis.expected_answer),
        predicted_answer=compact_json(analysis.predicted_answer),
        pred_error=analysis.pred_error or "",
        auto_labels="; ".join(analysis.auto_labels) or "(none)",
        candidate_labels="; ".join(analysis.candidate_labels) or "(none)",
        notes=analysis.notes or "",
    )
    payload = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    response = await try_invoke_with_retries(
        model,
        payload,
        max_retries=max_retries,
        timeout_seconds=timeout_seconds,
        node_name="Error inspector",
        raise_on_failure=False,
    )
    if response is None:
        return replace(
            analysis,
            inspector_error="LLM inspector returned no structured response.",
            needs_review=True,
        )

    try:
        inspector_labels = parse_labels("; ".join(response.labels))
    except ValueError as exc:
        return replace(
            analysis,
            inspector_error=f"Invalid inspector labels: {exc}",
            needs_review=True,
        )

    final_labels = resolve_final_labels(
        auto_labels=set(analysis.auto_labels),
        candidate_labels=set(analysis.candidate_labels),
        manual_labels=set(analysis.manual_labels),
        inspector_labels=inspector_labels,
        use_candidates_as_labels=use_candidates_as_labels,
    )
    return replace(
        analysis,
        labels=final_labels,
        inspector_labels=sort_labels(inspector_labels),
        inspector_confidence=response.confidence,
        inspector_rationale=dict(response.rationale),
        inspector_error=None,
        needs_review=not final_labels,
    )
