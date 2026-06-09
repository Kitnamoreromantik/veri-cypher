import json
from dataclasses import asdict, dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage


@dataclass
class MyState:
    """
    The state of the LLM workflow.

    Attributes:
        user_messages: User messages for the current chat session.
        query: Generated Cypher query.
        query_explanation: Natural language explanation of the generated query (not always exists).
        query_result: Raw result returned from executing the Cypher query.
        query_evaluation: Binary evaluation of the query quality.
        query_routing_decision: Next workflow route chosen by the evaluator.
        query_feedback: LLM evaluation of the Cypher query correctness and quality.
        response_interpretation: Natural language enterpretation of the query outcome.
        hallucination_fix_instructions: Instructions for the Generator to fix any identified hallucinations.
    """

    user_messages: list[BaseMessage] = field(default_factory=list)
    query: str | None = None
    query_explanation: str | None = None
    query_result: Any | None = None
    query_evaluation: str | None = None
    query_routing_decision: str | None = None
    query_feedback: Any | None = None
    response_interpretation: str | None = None
    hallucination_fix_instructions: str | None = None

    def to_pretty_json(self) -> str:
        """Return a JSON-formatted string of the state with serializable messages."""
        data = asdict(self)
        data["user_messages"] = [
            {
                "type": msg.type,
                "content": msg.content,
                "metadata": msg.response_metadata,
                "kwargs": msg.additional_kwargs,
            }
            for msg in self.user_messages
        ]
        return json.dumps(data, indent=4, ensure_ascii=False)


@dataclass
class MySubgraphState:
    """
    The state of the Cypher entities validation and correction workflow.

    Attributes:
        query: Generated Cypher query.
        extracted_entities: List of entities to validate or correct.
        node_labels_validation_res: Generated Cypher query for validation or correction.
        node_props_validation_res: for not found entities - similar entities found in the database.
        hallucination_fix_instructions: Instructions for the Generator to fix any identified hallucinations.
    """

    query: str
    extracted_entities: Any | None = None
    node_labels_validation_res: Any | None = None
    node_props_validation_res: Any | None = None
    relationships_validation_res: Any | None = None
    hallucination_fix_instructions: str | None = None
