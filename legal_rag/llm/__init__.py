"""
LLM abstraction layer.
Factory function `get_llm` returns the right backend from config.
"""
from __future__ import annotations

from typing import Any

from .base import BaseLLM


def get_llm(llm_cfg: dict[str, Any]) -> BaseLLM:
    """Instantiate the configured LLM backend."""
    backend = llm_cfg.get("backend", "ollama")

    if backend == "ollama":
        from .ollama_client import OllamaLLM
        return OllamaLLM(
            base_url=llm_cfg.get("base_url", "http://localhost:11434"),
            model=llm_cfg.get("model", "llama3"),
            temperature=llm_cfg.get("temperature", 0.1),
            max_tokens=llm_cfg.get("max_tokens", 2048),
        )
    elif backend == "llamacpp":
        from .llamacpp_client import LlamaCppLLM
        return LlamaCppLLM(
            model_path=llm_cfg.get("model_path", ""),
            n_ctx=llm_cfg.get("n_ctx", 4096),
            n_threads=llm_cfg.get("n_threads", 8),
            temperature=llm_cfg.get("temperature", 0.1),
            max_tokens=llm_cfg.get("max_tokens", 2048),
        )
    elif backend == "openai_compat":
        from .openai_compat import OpenAICompatLLM
        return OpenAICompatLLM(
            base_url=llm_cfg.get("base_url", "http://localhost:1234/v1"),
            api_key=llm_cfg.get("api_key", "not-needed"),
            model=llm_cfg.get("model", "local-model"),
            temperature=llm_cfg.get("temperature", 0.1),
            max_tokens=llm_cfg.get("max_tokens", 2048),
        )
    else:
        raise ValueError(f"Unknown LLM backend: {backend!r}. Choose: ollama, llamacpp, openai_compat")


__all__ = ["BaseLLM", "get_llm"]
