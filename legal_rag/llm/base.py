"""
Abstract LLM interface. All backends implement this.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator


class BaseLLM(ABC):
    """Minimal interface every LLM backend must implement."""

    @abstractmethod
    def complete(self, prompt: str) -> str:
        """Return a completion for the given prompt."""
        ...

    @abstractmethod
    def stream(self, prompt: str) -> Iterator[str]:
        """Yield completion tokens as they arrive (or simulate streaming)."""
        ...

    def health_check(self) -> bool:
        """Return True if the backend is reachable. Override if needed."""
        return True
