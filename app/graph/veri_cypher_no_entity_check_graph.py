import warnings

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .edges import route_query
from .nodes import evaluate_query, run_memgraph_query
from .nodes.query_generator.generator import generate_cypher_query
from .states.state import MyState


def initialize_graph():
    """
    Initialize the VeriCypher ablation without the entity-checking validation subgraph.

    The evaluator still decides whether a query is accepted or needs another
    revision. If the evaluator requests entity validation, the workflow feeds
    the evaluator feedback directly back to the query generator instead of
    running named-entity extraction/checking and validation-feedback aggregation.
    """
    builder = StateGraph(MyState)

    builder.add_node("🤖 Query generator", generate_cypher_query)
    builder.add_node("🔄 Executor", run_memgraph_query)
    builder.add_node("⚖️ Query evaluator", evaluate_query)

    builder.add_edge(START, "🤖 Query generator")
    builder.add_edge("🤖 Query generator", "🔄 Executor")
    builder.add_edge("🔄 Executor", "⚖️ Query evaluator")
    builder.add_conditional_edges(
        "⚖️ Query evaluator",
        route_query,
        {
            "Accept": END,
            "Validate entities": "🤖 Query generator",
            "Revise query": "🤖 Query generator",
        },
    )

    warnings.simplefilter("error", SyntaxWarning)
    return builder.compile(checkpointer=MemorySaver())
