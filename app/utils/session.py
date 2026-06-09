import contextvars

from experiment_config import GraphConfig, PromptPaths, RuntimeConfig
from llm.registry import build_llm_nodes
from utils.logger import log_banner, logger
from utils.initialization import initialize_llm_clients, initialize_prompts
from utils.llm_usage import USAGE_SESSION_KEY, new_usage_tracker

# Thread-safe context variable for global access
_user_session_var = contextvars.ContextVar("user_session", default=None)


class QASessionContext:
    """
    A per-question global session store, safely accessible across async LangGraph calls.
    """

    def __init__(self):
        self._store = {}

    def set(self, key, value):
        self._store[key] = value

    def get(self, key):
        return self._store.get(key)

    def reset(self):
        self._store = {}

    def activate(self):
        """Make this instance the current global session."""
        _user_session_var.set(self)


# Global accessor
def get_session() -> QASessionContext:
    return _user_session_var.get()


def get_llm_nodes():
    user_session = get_session()
    if user_session is None or user_session.get("llm_nodes") is None:
        raise RuntimeError(
            "LLM node registry is not initialized in the active session."
        )
    return user_session.get("llm_nodes")


def initialize_session(
    llm_model: str,
    *,
    graph_workflow: str,
    graph: GraphConfig,
    prompts: PromptPaths,
    runtime: RuntimeConfig,
):
    log_banner("New question -> new LLMs initialization", width=70)

    session = QASessionContext()
    session.reset()
    session.activate()  # make session variables globally accessible

    session.set("attempts_counter", 0)  # query generation iterations
    session.set(USAGE_SESSION_KEY, new_usage_tracker())
    session.set("debug_mode", runtime.debug_mode)
    session.set("max_llm_api_error_retries", runtime.max_llm_api_error_retries)
    session.set("llm_request_timeout_seconds", runtime.llm_request_timeout_seconds)
    session.set("graph_workflow", graph_workflow)
    session.set("memgraph_host", runtime.memgraph.host)
    session.set("memgraph_port", runtime.memgraph.port)
    session.set("graph_name", graph.name)
    session.set("relationship_schema_path", graph.relationships_schema_path)
    session.set("nodes_schema_path", graph.nodes_schema_path)

    llm_nodes = build_llm_nodes(
        graph=graph,
        prompts=prompts,
        default_model=llm_model,
        workflow=graph_workflow,
    )
    session.set("llm_nodes", llm_nodes)

    settings = {llm_node.model_key: llm_model for llm_node in llm_nodes.all}

    llm_clients = initialize_llm_clients(llm_nodes, settings)
    session.set("llm_clients", llm_clients)
    for key, (client, model_id) in llm_clients.items():
        session.set(key, client)
        logger.info(f"Initialized {llm_nodes.by_key[key].model_label} <- {model_id}")

    session_prompts = initialize_prompts(llm_nodes)
    for k, v in session_prompts.items():
        session.set(k, v)

    return session
