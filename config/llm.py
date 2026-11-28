"""
config/llm.py — Wrapping de freellmapi via LangChain.

freellmapi expose une API compatible OpenAI (v1/chat/completions).
On utilise ChatOpenAI en pointant base_url sur le serveur local.
"""

from __future__ import annotations

import os
from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

FREELLMAPI_BASE_URL = os.getenv("FREELLMAPI_BASE_URL", "http://localhost:3001/v1")
FREELLMAPI_API_KEY  = os.getenv("FREELLMAPI_API_KEY", "")
FREELLMAPI_MODEL    = os.getenv("FREELLMAPI_MODEL",     "auto")   # adapter selon le modèle chargé


@lru_cache(maxsize=4)
def get_llm(
    temperature: float = 0.0,
    max_tokens: int = 4096,
    streaming: bool = True,
) -> BaseChatModel:
    """
    Retourne une instance ChatOpenAI configurée pour freellmapi.

    - temperature=0 pour les nœuds déterministes (Coder, Executor)
    - temperature=0.3 pour le Planner (plus créatif)
    """
    if not FREELLMAPI_API_KEY:
        raise RuntimeError("FREELLMAPI_API_KEY non définie")
    return ChatOpenAI(
        base_url=FREELLMAPI_BASE_URL,
        api_key=SecretStr(FREELLMAPI_API_KEY),
        model=FREELLMAPI_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,  # type: ignore[call-arg]  # alias pydantic de max_completion_tokens
        streaming=streaming,
    )


# Variantes préconfigurées
llm_precise  = get_llm(temperature=0.0)   # Coder / Executor / Reviewer
llm_creative = get_llm(temperature=0.3)   # Planner
