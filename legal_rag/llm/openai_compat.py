"""
OpenAI-compatible endpoint backend.
Works with: LM Studio, Jan, Koboldcpp, vLLM, LocalAI, or any server
that serves the /v1/chat/completions endpoint.
"""
from __future__ import annotations

import json
from collections.abc import Iterator

import httpx

from .base import BaseLLM


class OpenAICompatLLM(BaseLLM):
    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",
        api_key: str = "not-needed",
        model: str = "local-model",
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ):
        self.base_url = base_url.rstrip("/")
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _build_payload(self, prompt: str, stream: bool = False) -> dict:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": stream,
        }

    def complete(self, prompt: str) -> str:
        url = f"{self.base_url}/chat/completions"
        try:
            resp = httpx.post(
                url,
                json=self._build_payload(prompt, stream=False),
                headers=self.headers,
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except httpx.ConnectError:
            raise RuntimeError(
                f"Cannot connect to OpenAI-compatible server at {self.base_url}. "
                "Make sure your local server (LM Studio, Jan, etc.) is running."
            ) from None

    def stream(self, prompt: str) -> Iterator[str]:
        url = f"{self.base_url}/chat/completions"
        with httpx.stream(
            "POST",
            url,
            json=self._build_payload(prompt, stream=True),
            headers=self.headers,
            timeout=120,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                line = line.strip()
                if not line or line == "data: [DONE]":
                    continue
                if line.startswith("data: "):
                    try:
                        data = json.loads(line[6:])
                        delta = data["choices"][0].get("delta", {})
                        token = delta.get("content", "")
                        if token:
                            yield token
                    except (json.JSONDecodeError, KeyError):
                        continue

    def health_check(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/models", headers=self.headers, timeout=5)
            return resp.status_code == 200
        except Exception:
            return False
