from __future__ import annotations

import os
from base64 import b64encode
from typing import Callable

from dotenv import find_dotenv, load_dotenv
from langchain_gigachat.chat_models.gigachat import GigaChat
from langchain_openai import ChatOpenAI  # For OpenRouter via OpenAI-compatible interface

# Load environment variables
load_dotenv(find_dotenv())
gpt_api_key = os.getenv("OPENAI_API_KEY")
giga_client_id = os.getenv("GIGA_CLIENT_ID")
giga_client_secret = os.getenv("GIGA_CLIENT_SECRET")
openrouter_key = os.getenv("OPENROUTER_KEY")

_CLIENT_BUILDERS: dict[str, Callable[[str], object]] = {}


MODEL_LIST = [
    "openrouter:openai/gpt-4o-2024-11-20", # done
    "gigachat:GigaChat-2-Max", # done
    "openrouter:qwen/qwen3-coder:free",
    "openrouter:qwen/qwen3-235b-a22b-2507:free",
    "openrouter:anthropic/claude-sonnet-4",
    "openrouter:google/gemini-2.5-pro",
    "openrouter:deepseek/deepseek-chat",
    "openrouter:deepseek/deepseek-r1",
]


def _build_gigachat(model_name: str) -> GigaChat:
    """
    GigaChat-specific LLM-client builder.
    """
    creds = b64encode(f"{giga_client_id}:{giga_client_secret}".encode()).decode()
    return GigaChat(
        credentials=creds,
        scope="GIGACHAT_API_CORP",
        model=model_name,
        verify_ssl_certs=False,
        temperature=0.9,
        max_tokens=350,
    )


def _build_openrouter(model_name: str) -> ChatOpenAI:
    """
    OpenRouter LLM-client builder using OpenAI-compatible interface.
    """
    return ChatOpenAI(
        model=model_name,
        temperature=0.9,
        max_tokens=None,
        api_key=openrouter_key,
        base_url="https://openrouter.ai/api/v1",
    )


_CLIENT_BUILDERS["gigachat"] = _build_gigachat
_CLIENT_BUILDERS["openrouter"] = _build_openrouter


def get_llm(model_id: str) -> object:
    """
    Model getter interface.
    model_id examples: 'gigachat:GigaChat-2-Max', 'openrouter:openai/gpt-4o-2024-11-20'
    """
    provider, _, name = model_id.partition(":")
    try:
        builder = _CLIENT_BUILDERS[provider.lower()]
    except KeyError:
        raise ValueError(f"Unknown LLM provider '{provider}'")
    return builder(name)