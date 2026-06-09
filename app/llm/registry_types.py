"""Shared data structures for declaring LLM-backed graph nodes.

The registry configuration uses these small immutable records to describe which
model, prompts, schemas, and structured-output contract belong to each LangGraph
node. Runtime initialization code consumes these records to create LangChain
clients and load prompt templates.
"""

from __future__ import annotations
from dataclasses import dataclass
from pydantic import BaseModel


@dataclass(frozen=True)
class Prompt:
    """Reference to a prompt or schema file that should be loaded into session.

    Attributes:
        key: Session key used by graph nodes to retrieve the loaded content.
        path: Filesystem path to the prompt or schema text file.
    """

    key: str
    path: str


@dataclass(frozen=True)
class NodeLLM:
    """Configuration for one LLM-backed node in the graph.

    Attributes:
        model_key: Internal session/settings key for the node's LLM client.
        model_label: Human-readable label used in logs and node lookups.
        default_model: Provider-qualified model id used when settings do not
            explicitly override this node.
        output_schema: Optional Pydantic model enabling structured output.
        sys_prompt: Optional system prompt file reference.
        usr_prompt_template: Optional user prompt template file reference.
        data_schemas: Optional schema files injected into the system prompt.
    """

    model_key: str
    model_label: str
    default_model: str | None = None
    output_schema: type[BaseModel] | None = None
    sys_prompt: Prompt | None = None
    usr_prompt_template: Prompt | None = None
    data_schemas: list[Prompt] | None = None


class LLMNodeRegistry:
    """Read-only lookup wrapper around a list of ``NodeLLM`` declarations."""

    def __init__(self, nodes: list[NodeLLM]):
        """Create a registry from ordered node declarations."""
        self._nodes = nodes

    @property
    def all(self) -> list[NodeLLM]:
        """Return node declarations in their configured order."""
        return self._nodes

    @property
    def by_label(self) -> dict[str, NodeLLM]:
        """Return declarations keyed by human-readable model label."""
        return {spec.model_label: spec for spec in self._nodes}

    @property
    def by_key(self) -> dict[str, NodeLLM]:
        """Return declarations keyed by internal model key."""
        return {spec.model_key: spec for spec in self._nodes}
