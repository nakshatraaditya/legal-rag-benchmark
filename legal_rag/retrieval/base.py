"""Shared contract and helpers for retrieval backends.

Every backend returns hits in one shape so a single relevance threshold and a
single eval harness work across all of them:

    {"id", "score", "document", "text", "metadata": {filename, section, matter, ...}}

``score`` is always cosine similarity in [-1, 1], never a raw distance or a
fusion score, so ``retrieval.min_score`` means the same thing everywhere.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any, Protocol, runtime_checkable

RRF_K = 60


class Embedder(Protocol):
    """Minimal embedding interface (see embedder.py)."""

    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


@runtime_checkable
class Retriever(Protocol):
    """The interface every backend implements."""

    def ingest_chunks(self, chunks: Iterable[Any], matter: str = "general") -> int: ...

    def search(
        self,
        query: str,
        top_k: int = 5,
        wing: str | None = None,
        matter: str | None = None,
    ) -> list[dict]: ...

    def list_matters(self) -> list[str]: ...

    def clear_matter(self, matter: str) -> int: ...

    def clear_all(self) -> int: ...

    def status(self) -> dict[str, Any]: ...


def normalise_matter(matter: str | None) -> str:
    """Slugify a matter name into a stable metadata key."""
    return re.sub(r"[^a-z0-9]+", "_", (matter or "general").lower()).strip("_") or "general"


def resolve_matter_key(wing: str | None, matter: str | None) -> str | None:
    """Resolve the matter filter from either a matter name or a ``wing_`` label."""
    if matter:
        return normalise_matter(matter)
    if wing:
        return wing[5:] if wing.startswith("wing_") else normalise_matter(wing)
    return None


def chunk_field(chunk: Any, *names: str, default: str = "") -> str:
    """Read the first present attribute or key from a chunk object or dict."""
    if isinstance(chunk, dict):
        for name in names:
            if chunk.get(name) is not None:
                return chunk[name]
        return default
    for name in names:
        value = getattr(chunk, name, None)
        if value is not None:
            return value
    return default


def chunk_metadata(chunk: Any, matter: str, **extra: str) -> dict[str, str]:
    """Build the metadata every backend stores for a chunk."""
    return {
        "filename": chunk_field(chunk, "filename", "source"),
        "section": chunk_field(chunk, "section", default=""),
        "matter": matter,
        "matter_key": normalise_matter(matter),
        **extra,
    }


def prepare_chunks(chunks: Iterable[Any], matter: str, **extra_meta: str) -> tuple[list[str], list[dict]]:
    """Drop blank chunks and return their texts alongside metadata."""
    texts: list[str] = []
    metadatas: list[dict] = []
    for chunk in chunks:
        text = chunk_field(chunk, "text", "content", "page_content")
        if not text or not str(text).strip():
            continue
        texts.append(str(text))
        metadatas.append(chunk_metadata(chunk, matter, **extra_meta))
    return texts, metadatas


def make_hit(chunk_id: Any, score: float, text: str, metadata: dict | None) -> dict:
    """Build a hit in the shape every backend returns."""
    return {
        "id": chunk_id,
        "score": round(float(score), 4),
        "document": text,
        "text": text,
        "metadata": metadata or {},
    }


def where_clause(*conditions: dict | None) -> dict | None:
    """Combine ChromaDB metadata filters, using ``$and`` only when needed."""
    active = [c for c in conditions if c]
    if not active:
        return None
    if len(active) == 1:
        return active[0]
    return {"$and": active}


def tokenize(text: str | None) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


class BM25Index:
    """A BM25 index over a fixed set of chunks, reusable across queries.

    Building the index tokenizes every document, which is the expensive part;
    scoring a query against a built index is cheap.
    """

    def __init__(self, ids: list[str], docs: list[str]):
        self.ids = list(ids)
        self.docs = list(docs)
        self._bm25 = None
        if self.docs:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([tokenize(d) for d in self.docs])

    def ranks(self, query: str) -> dict[str, int]:
        """Rank documents by BM25, keeping only non-zero scores. 1-based ranks."""
        if self._bm25 is None:
            return {}
        scores = self._bm25.get_scores(tokenize(query))
        # Break ties on document text: ids are random per ingest, and row order
        # varies by store, so neither is stable across two builds of one corpus.
        order = sorted(range(len(self.docs)), key=lambda i: (-scores[i], self.docs[i]))
        return {self.ids[i]: rank for rank, i in enumerate(order, 1) if scores[i] > 0}


def bm25_ranks(ids: list[str], docs: list[str], query: str) -> dict[str, int]:
    """Rank documents by BM25, keeping only non-zero scores. 1-based ranks."""
    return BM25Index(ids, docs).ranks(query)


def rrf_fuse(*rank_maps: dict[str, int], k: int = RRF_K) -> dict[str, float]:
    """Reciprocal Rank Fusion over one or more {id: rank} maps."""
    fused: dict[str, float] = {}
    for ranks in rank_maps:
        for chunk_id, rank in ranks.items():
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return fused


def cosine_lookup(collection: Any, query_embedding: list[float], ids: list[str]) -> dict[str, float]:
    """Cosine similarity between a query and stored (normalised) embeddings."""
    if not ids:
        return {}
    got = collection.get(ids=ids, include=["embeddings"])
    # ChromaDB returns embeddings as a numpy array; `or []` would raise on it.
    got_ids = got.get("ids")
    embeddings = got.get("embeddings")
    if got_ids is None or embeddings is None:
        return {}
    out: dict[str, float] = {}
    for chunk_id, embedding in zip(got_ids, embeddings, strict=True):
        if embedding is not None and len(embedding):
            out[chunk_id] = float(sum(a * b for a, b in zip(query_embedding, embedding, strict=True)))
    return out


class KnowledgeGraphStubs:
    """No-op knowledge-graph methods for backends that have no graph."""

    def kg_available(self) -> bool:
        return False

    def kg_parties(self, matter: str | None = None) -> list[str]:
        return []

    def kg_effective_date(self, matter: str | None = None) -> str | None:
        return None

    def kg_termination_date(self, matter: str | None = None) -> str | None:
        return None

    def kg_matter_summary(self, matter: str | None = None) -> dict | None:
        return None
