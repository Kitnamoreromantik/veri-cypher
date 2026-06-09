import warnings

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes import run_memgraph_query
from .nodes.query_generator.generator import generate_cypher_query
from .states.state import MyState


def initialize_graph():
    """
    Initializes a simplified LLM-based LangGraph workflow
    with Query generator -> Executor.
    """
    builder = StateGraph(MyState)

    # Core nodes
    builder.add_node("🤖 Query generator", generate_cypher_query)
    builder.add_node("🔄 Executor", run_memgraph_query)

    # Edges
    builder.add_edge(START, "🤖 Query generator")
    builder.add_edge("🤖 Query generator", "🔄 Executor")
    builder.add_edge("🔄 Executor", END)

    # Compile
    warnings.simplefilter("error", SyntaxWarning)
    graph = builder.compile(checkpointer=MemorySaver())

    return graph
