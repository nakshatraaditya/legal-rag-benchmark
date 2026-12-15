"""Token counting that matches the embedding model actually used.

Chunk sizes must be measured with the embedder's own tokenizer. A character
heuristic will happily emit an 800-token chunk for a model that encodes 256 —
the tail is silently dropped and becomes unretrievable.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

# Conservative default if the real tokenizer cannot be loaded. English prose is
# roughly four characters per token; legal text with citations runs denser.
CHARS_PER_TOKEN = 4


def approximate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


@lru_cache(maxsize=4)
def _load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    name = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
    return AutoTokenizer.from_pretrained(name)


@lru_cache(maxsize=4)
def model_token_limit(model_name: str, default: int = 256) -> int:
    """Maximum tokens the model actually encodes; the rest is truncated.

    Read from SentenceTransformer.max_seq_length, not the tokenizer's
    model_max_length — for all-MiniLM-L6-v2 those are 256 and 512, and it is
    the smaller one that silently drops text.
    """
    try:
        from sentence_transformers import SentenceTransformer

        limit = SentenceTransformer(model_name, device="cpu").max_seq_length
        if limit:
            return int(limit)
    except Exception:
        pass
    try:
        limit = _load_tokenizer(model_name).model_max_length
    except Exception:
        return default
    return default if not limit or limit > 100_000 else int(limit)


def get_token_counter(model_name: str | None = None) -> Callable[[str], int]:
    """Return a token counter for the model, falling back to the heuristic."""
    if not model_name:
        return approximate_tokens
    try:
        tokenizer = _load_tokenizer(model_name)
    except Exception:
        return approximate_tokens

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return count
