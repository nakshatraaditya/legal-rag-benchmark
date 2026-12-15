"""Dense + BM25 retrieval fused with Reciprocal Rank Fusion.

Ranking is by RRF, but the reported ``score`` stays dense cosine similarity so
one ``min_score`` threshold works across every backend. The raw fusion value is
kept in ``rrf`` for debugging.

The BM25 index for each matter is built once and cached. It is rebuilt when
this retriever ingests or deletes chunks, or when the set of chunk IDs under
the filter changes (another process wrote to the same store). Chunk IDs are
random UUIDs that are never reused or updated in place, so the ID set is a
complete change fingerprint: a delete followed by an add of the same number
of chunks still changes it. Checking it costs one IDs-only read per query,
far cheaper than re-tokenizing the whole matter as every query did before.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .base import (
    RRF_K,
    BM25Index,
    Embedder,
    KnowledgeGraphStubs,
    make_hit,
    resolve_matter_key,
    rrf_fuse,
)
from .flat import FlatRetriever


class HybridRetriever(KnowledgeGraphStubs):
    def __init__(
        self,
        persist_dir: str | Path,
        collection_name: str = "legal_rag_hybrid",
        embedder: Embedder | None = None,
        rrf_k: int = RRF_K,
        distance: str = "cosine",
    ):
        self.dense = FlatRetriever(persist_dir, collection_name, embedder, distance)
        self.rrf_k = rrf_k
        self._bm25_cache: dict[tuple, tuple[BM25Index, list[dict]]] = {}

    def _invalidate(self) -> None:
        self._bm25_cache.clear()

    def _bm25_for(self, where: dict | None) -> tuple[BM25Index, list[dict]]:
        fingerprint = hash(frozenset(self.dense.fetch_ids(where)))
        key = (repr(sorted((where or {}).items())), fingerprint)
        cached = self._bm25_cache.get(key)
        if cached is None:
            ids, docs, metas = self.dense.fetch(where)
            # Drop stale entries for this filter (its chunk set changed).
            self._bm25_cache = {k: v for k, v in self._bm25_cache.items() if k[0] != key[0]}
            cached = (BM25Index(ids, docs), metas)
            self._bm25_cache[key] = cached
        return cached

    def ingest_chunks(self, chunks: Iterable[Any], matter: str = "general") -> int:
        self._invalidate()
        return self.dense.ingest_chunks(chunks, matter)

    def list_matters(self) -> list[str]:
        return self.dense.list_matters()

    def clear_matter(self, matter: str) -> int:
        self._invalidate()
        return self.dense.clear_matter(matter)

    def clear_all(self) -> int:
        self._invalidate()
        return self.dense.clear_all()

    def status(self) -> dict[str, Any]:
        return self.dense.status()

    def fused_search(self, query: str, top_k: int, where: dict | None) -> list[dict]:
        """Fuse dense and BM25 rankings over the chunks matching ``where``."""
        pool = max(top_k * 3, 20)
        query_embedding = self.dense.embedder.embed_query(query)

        dense_hits = self.dense.query_raw(query_embedding, pool, where)
        dense_rank = {h["id"]: i for i, h in enumerate(dense_hits, 1)}
        by_id = {h["id"]: dict(h, cos=h["score"]) for h in dense_hits}

        index, metas = self._bm25_for(where)
        if not index.ids:
            return dense_hits[:top_k]
        bm25_rank = index.ranks(query)
        for i, chunk_id in enumerate(index.ids):
            if chunk_id in bm25_rank and chunk_id not in by_id:
                by_id[chunk_id] = dict(make_hit(chunk_id, 0.0, index.docs[i], metas[i]), cos=None)

        fused = rrf_fuse(dense_rank, bm25_rank, k=self.rrf_k)
        # Tie on chunk text, not the randomly generated id.
        ranked = sorted(fused, key=lambda cid: (-fused[cid], by_id[cid]["text"]))[:top_k]

        # Chunks that only surfaced via BM25 have no cosine score yet.
        missing = [cid for cid in ranked if by_id[cid]["cos"] is None]
        recovered = self.dense.cosine_for(query_embedding, missing)

        hits = []
        for chunk_id in ranked:
            entry = by_id[chunk_id]
            cos = entry["cos"]
            hit = make_hit(
                chunk_id,
                cos if cos is not None else recovered.get(chunk_id, 0.0),
                entry["text"],
                entry["metadata"],
            )
            hit["rrf"] = round(fused[chunk_id], 5)
            hits.append(hit)
        return hits

    def search(
        self,
        query: str,
        top_k: int = 5,
        wing: str | None = None,
        matter: str | None = None,
    ) -> list[dict]:
        matter_key = resolve_matter_key(wing, matter)
        return self.fused_search(query, top_k, {"matter_key": matter_key} if matter_key else None)
