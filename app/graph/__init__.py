from .veri_cypher_graph import initialize_graph
from .veri_cypher_no_entity_check_graph import (
    initialize_graph as initialize_veri_cypher_no_entity_check_graph,
)
from .single_llm_graph import initialize_graph as initialize_single_llm_graph

GRAPH_INITIALIZERS = {
    "veri_cypher": initialize_graph,
    "veri_cypher_no_entity_check": initialize_veri_cypher_no_entity_check_graph,
    "single_llm": initialize_single_llm_graph,
}


def get_graph_initializer(graph_workflow: str):
    try:
        return GRAPH_INITIALIZERS[graph_workflow]
    except KeyError as err:
        supported_workflows = ", ".join(sorted(GRAPH_INITIALIZERS))
        raise ValueError(
            f"Unsupported graph workflow: {graph_workflow!r}. "
            f"Supported values: {supported_workflows}."
        ) from err


__all__ = [
    "GRAPH_INITIALIZERS",
    "get_graph_initializer",
    "initialize_graph",
    "initialize_single_llm_graph",
    "initialize_veri_cypher_no_entity_check_graph",
]
