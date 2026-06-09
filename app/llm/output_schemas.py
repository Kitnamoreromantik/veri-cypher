"""Pydantic schemas for structured LLM responses.

These models describe the shapes returned by LangChain's structured-output
wrappers. They are intentionally independent from the node registry so they can
be reused by runtime graph nodes, offline metrics, and tests without importing
prompt or model configuration.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from pydantic import BaseModel, Field, field_validator
from typing_extensions import Literal

MAX_FEEDBACK_CHARS = 800


class QueryWithExplanation(BaseModel):
    """Structured output from the Cypher query generator.

    Attributes:
        code: Complete executable Cypher query, without markdown wrappers.
        code_explanation: Short explanation of the query intent, clauses, and
            assumptions.
    """

    code: str = Field(
        description="Complete, runnable Cypher query produced by the LLM (no wrappers or markdown)."
    )
    code_explanation: str = Field(
        description="Concise explanation of the query's intent, main clauses, and any assumptions."
    )

    @field_validator("code")
    @classmethod
    def code_must_not_be_blank(cls, value: str) -> str:
        """Reject structured responses that contain no executable query."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Generated Cypher query must not be empty.")
        return stripped


class Feedback(BaseModel):
    """Structured output from the Cypher query evaluator.

    Attributes:
        evaluation: Verdict for whether the query answers the user question.
        routing_decision: Next workflow step after evaluation.
        feedback: Justification for the verdict and, when needed, concrete
            guidance for improving the query.
    """

    evaluation: Literal["Accept", "Incorrect", "Error or empty"] = Field(
        description="Evaluate the query as either 'Accept', 'Incorrect', or 'Error or empty' depending on execution and logical validity."
    )
    routing_decision: Literal["Accept", "Revise query", "Validate entities"] = Field(
        default="Revise query",
        description=(
            "Choose the next workflow step. Use 'Accept' only when evaluation is "
            "'Accept'. Use 'Validate entities' only when the failure is likely due "
            "to missing or hallucinated graph labels, relationship types, property "
            "names, or literal entity/property values. Use 'Revise query' for "
            "syntax errors, Cypher type/operator errors, malformed output, logical "
            "flaws, incomplete queries, or other cases where evaluator feedback is "
            "enough for regeneration."
        ),
    )
    feedback: str = Field(
        description="If not accepted, explain what's wrong and how to improve the query. "
        "If accepted, briefly justify the verdict. Keep this under 600 characters."
    )

    @field_validator("feedback")
    @classmethod
    def feedback_must_be_bounded(cls, value: str) -> str:
        """Keep verbose evaluator responses from cascading into later prompts."""
        stripped = value.strip()
        if len(stripped) <= MAX_FEEDBACK_CHARS:
            return stripped
        return f"{stripped[: MAX_FEEDBACK_CHARS - 3].rstrip()}..."


class CypherNameExtraction(BaseModel):
    """Structured output for entities and literal values extracted from Cypher.

    Attributes:
        node_labels: Node labels used in the query, without leading colons.
        node_property_values: Triples of node label, property name, and property
            value. Use ``None`` when a property is referenced without a literal
            value.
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
        ),
    )


class Judge(BaseModel):
    """Structured output from the LLM-as-a-judge metric.

    Attributes:
        score: Binary correctness score, where 1 is correct and 0 is incorrect.
        explanation: Short justification for the assigned score.
    """

    score: int = Field(description="Binary score: 1 for correct, 0 for incorrect.")
    explanation: str = Field(description="Short justification for the assigned score.")


class ErrorInspection(BaseModel):
    """Structured output from the error-taxonomy inspector.

    Attributes:
        labels: Zero or more taxonomy labels assigned to the erroneous sample.
        rationale: Short rationale keyed by label.
        confidence: Coarse confidence in the annotation.
    """

    labels: List[
        Literal[
            "Syntax Error",
            "Wrong Ent/Rel/Property type",
            "Reversed Direction",
            "Entity Linking",
            "Schema Violation",
            "Pattern Not Aligned with Question",
            "Incorrect Grouping",
            "Incorrect Filtering",
            "Results Not Aligned with Question",
            "Incorrect Deduplication",
        ]
    ] = Field(
        default_factory=list,
        description="Zero or more labels from the fixed error taxonomy.",
    )
    rationale: dict[str, str] = Field(
        default_factory=dict,
        description="Brief rationale for each selected label, keyed by label name.",
    )
    confidence: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Confidence in the multi-label error annotation.",
    )
