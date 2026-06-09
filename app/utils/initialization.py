from langchain_core.prompts import PromptTemplate
from llm.factory import get_llm
from llm.registry import LLMNodeRegistry


class QASessionContext:
    """
    A replacement for cl.user_session, to be reseted per question.
    """

    def __init__(self):
        self._store = {}

    def set(self, key, value):
        self._store[key] = value

    def get(self, key):
        return self._store.get(key)

    def reset(self):
        self._store = {}


def initialize_llm_clients(llm_nodes: LLMNodeRegistry, settings: dict) -> dict:
    """
    Instantiates all LLM clients based on user settings and node definitions.
    Each client is optionally wrapped with a structured output schema.

    Args:
        llm_nodes (LLMNodeRegistry): The LLM node configuration.
        settings (dict): The user-selected model settings from Chainlit UI.

    Returns:
        dict: A mapping {model_key: llm_client} for registration in user session.
    """
    clients = {}
    for node in llm_nodes.all:
        model_id = settings.get(node.model_key, node.default_model)
        if model_id is None:
            raise ValueError(
                f"No model configured for LLM node '{node.model_key}'. "
                "Set it in the experiment YAML axes.llms or explicit node settings."
            )
        client = get_llm(model_id)
        if node.output_schema:
            client = client.with_structured_output(
                node.output_schema,
                include_raw=True,
            )
        clients[node.model_key] = (client, model_id)
    return clients


def initialize_prompts(llm_nodes: LLMNodeRegistry) -> dict:
    """
    Loads and returns all prompt templates and data schemas required by LLM nodes.

    For each LLM node defined in the registry:
    - Loads referenced schema files (if any) and registers them under `schema.key`.
    - Loads system prompts and formats them with schema values, if any.
    - Loads user prompts as PromptTemplate and registers them under their defined `key`.

    Args:
        llm_nodes (LLMNodeRegistry): The registry of LLM nodes.

    Returns:
        dict: A dictionary mapping each defined `Prompt.key` to its loaded value.
    """
    session_prompts = {}

    # Load and store unique schemas:
    loaded_schemas = {}
    for node in llm_nodes.all:
        for schema in node.data_schemas or []:
            if schema.key not in loaded_schemas:
                with open(schema.path, "r", encoding="utf-8") as f:
                    content = f.read()
                    loaded_schemas[schema.key] = content
                    session_prompts[schema.key] = content

    # Load system and user prompts:
    for node in llm_nodes.all:
        if node.sys_prompt:
            with open(node.sys_prompt.path, "r", encoding="utf-8") as f:
                sys_prompt = f.read()
            if node.data_schemas:  # inject schemas if defined
                sys_prompt = sys_prompt.format(
                    **{
                        schema.key: loaded_schemas[schema.key]
                        for schema in node.data_schemas
                    }
                )
            session_prompts[node.sys_prompt.key] = sys_prompt

        if node.usr_prompt_template:
            with open(node.usr_prompt_template.path, "r", encoding="utf-8") as f:
                template = PromptTemplate.from_template(f.read())
            session_prompts[node.usr_prompt_template.key] = template

    return session_prompts
