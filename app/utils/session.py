import contextvars
from llm.registry import LLM_NODES
from utils.logger import log_banner, logger
from utils.initialization_utils import initialize_llm_clients, initialize_prompts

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


def initialize_session(llm_index):
    log_banner("New question -> new LLMs initialization", width=70)

    global session
    session = QASessionContext()
    session.reset()
    session.activate()  # make session variables globally accessible

    session.set("attempts_counter", 0)  # query generation iterations 

    settings = {
        llm_node.model_key: llm_node.choices[llm_index] for llm_node in LLM_NODES.all
    }

    llm_clients = initialize_llm_clients(LLM_NODES, settings)
    session.set("llm_clients", llm_clients)
    for key, (client, model_id) in llm_clients.items():
        session.set(key, client)
        logger.info(f"Initialized {LLM_NODES.by_key[key].model_label} <- {model_id}")

    session_prompts = initialize_prompts(LLM_NODES)
    for k, v in session_prompts.items():
        session.set(k, v)

    return session
