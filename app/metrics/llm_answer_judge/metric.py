"""LLM-as-a-judge metric for comparing expected and predicted answers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage

from llm.factory import get_llm
from llm.output_schemas import Judge
from utils.code import LLMInvocationError, try_invoke_with_retries

DEFAULT_JUDGE_MODEL = "openrouter:anthropic/claude-opus-4.8"
JUDGE_NODE_NAME = "LLM answer judge"

JUDGE_SYSTEM_PROMPT = """You are grading whether a predicted answer correctly answers a question according to a ground-truth answer.

The ground truth is authoritative. Return score 1 only when the prediction answers the same question and is semantically correct.
Return score 0 when the prediction is missing, uncertain, contradictory, incomplete, answers a different question, contains wrong values, or adds unsupported extra facts.

For IFC/building answers:
- Accept equivalent wording, formatting, row order, and harmless unit notation differences when the same facts and numbers are present.
- Accept concise summaries when they preserve all facts required by the question.
- For sets, lists, room breakdowns, counts, areas, quantities, and software/version answers, require all material items and numbers asked by the question.
- Do not grade the Cypher query itself; use it only as optional context for interpreting the prediction.

Return only the requested structured output: binary score 0 or 1 and a short explanation."""


class AsyncJudgeModel(Protocol):
    """Minimal async invocation interface used by the metric."""

    async def ainvoke(self, payload: list[SystemMessage | HumanMessage]) -> Any:
        """Return a structured Judge response."""


@dataclass(frozen=True)
class LLMAnswerJudgeResult:
    """Detailed judge result for one predicted/expected answer pair."""

    score: int | None
    explanation: str | None = None
    judge_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_judge_model(model_id: str = DEFAULT_JUDGE_MODEL) -> Any:
    """Instantiate the configured judge model with structured output enabled."""
    return get_llm(model_id).with_structured_output(Judge, include_raw=True)


async def llm_answer_judge_result(
    *,
    judge_model: AsyncJudgeModel,
    question: Any,
    expected_answer: Any,
    predicted_answer: Any,
    predicted_code: str | None = None,
    max_retries: int = 3,
    timeout_seconds: int = 120,
) -> LLMAnswerJudgeResult:
    """Judge whether a predicted answer matches the expected answer."""
    if expected_answer is None or str(expected_answer).strip() == "":
        return LLMAnswerJudgeResult(
            score=None,
            judge_error="Missing expected answer",
        )
    if predicted_answer is None or str(predicted_answer).strip() == "":
        return LLMAnswerJudgeResult(
            score=0,
            explanation="The prediction is missing.",
        )

    payload = build_judge_payload(
        question=question,
        expected_answer=expected_answer,
        predicted_answer=predicted_answer,
        predicted_code=predicted_code,
    )
    try:
        judge_output = await try_invoke_with_retries(
            judge_model,
            payload,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            node_name=JUDGE_NODE_NAME,
            raise_on_failure=True,
        )
        return result_from_judge_output(judge_output)
    except LLMInvocationError as exc:
        return LLMAnswerJudgeResult(score=None, judge_error=str(exc))
    except Exception as exc:
        return LLMAnswerJudgeResult(
            score=None,
            judge_error=f"{type(exc).__name__}: {exc}",
        )


def build_judge_payload(
    *,
    question: Any,
    expected_answer: Any,
    predicted_answer: Any,
    predicted_code: str | None = None,
) -> list[SystemMessage | HumanMessage]:
    """Build the prompt messages for the judge model."""
    predicted_code_section = ""
    if predicted_code is not None and str(predicted_code).strip():
        predicted_code_section = (
            "\n\nGenerated Cypher query, for context only:\n"
            f"{str(predicted_code).strip()}"
        )

    user_prompt = (
        f"Question:\n{format_value(question)}\n\n"
        f"Ground truth answer:\n{format_value(expected_answer)}\n\n"
        f"Predicted answer:\n{format_value(predicted_answer)}"
        f"{predicted_code_section}"
    )
    return [
        SystemMessage(content=JUDGE_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]


def result_from_judge_output(output: Any) -> LLMAnswerJudgeResult:
    """Validate and normalize a structured Judge output."""
    if output is None:
        return LLMAnswerJudgeResult(score=None, judge_error="Judge returned no output")
    score = getattr(output, "score", None)
    if isinstance(score, bool) or score not in (0, 1):
        return LLMAnswerJudgeResult(
            score=None,
            judge_error=f"Judge returned non-binary score: {score!r}",
        )
    explanation = str(getattr(output, "explanation", "") or "").strip()
    return LLMAnswerJudgeResult(score=int(score), explanation=explanation or None)


def format_value(value: Any) -> str:
    """Return a stable prompt representation for arbitrary JSON-like values."""
    if value is None:
        return "null"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).strip()

