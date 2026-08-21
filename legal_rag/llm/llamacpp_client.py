"""
LlamaCpp backend.
Requires: pip install llama-cpp-python
Download a GGUF model, set the path in config.yaml under llm.llamacpp.model_path.
"""
from __future__ import annotations

from collections.abc import Iterator

from .base import BaseLLM


class LlamaCppLLM(BaseLLM):
    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_threads: int = 8,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ):
        if not model_path:
            raise ValueError(
                "model_path must be set in config.yaml under llm.llamacpp.model_path"
            )
        try:
            from llama_cpp import Llama
        except ImportError:
            raise ImportError(
                "llama-cpp-python not installed. Run: pip install llama-cpp-python\n"
                "On Apple Silicon, add: CMAKE_ARGS='-DLLAMA_METAL=on' before pip install"
            ) from None
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            verbose=False,
        )
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, prompt: str) -> str:
        output = self.llm(
            prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            echo=False,
        )
        return output["choices"][0]["text"]

    def stream(self, prompt: str) -> Iterator[str]:
        for chunk in self.llm(
            prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            echo=False,
            stream=True,
        ):
            token = chunk["choices"][0].get("text", "")
            if token:
                yield token
