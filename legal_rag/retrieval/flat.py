"""Dense vector search over ChromaDB — the baseline backend."""
from __future__ import annotations

import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .base import (
    Embedder,
    KnowledgeGraphStubs,
    cosine_lookup,
    make_hit,
    normalise_matter,
    prepare_chunks,
    resolve_matter_key,
)


class FlatRetriever(KnowledgeGraphStubs):
    def __init__(
        self,
        persist_dir: str | Path,
        collection_name: str = "legal_rag_flat",
        embedder: Embedder | None = None,
        distance: str = "cosine",
    ):
        if embedder is None:
            raise ValueError("FlatRetriever requires an embedder (see embedder.py)")

        import chromadb

        self.persist_dir = str(persist_dir)
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": distance},
        )

    def add(self, texts: list[str], metadatas: list[dict]) -> int:
        """Embed and store pre-prepared texts. Shared by the derived backends."""
        if not texts:
            return 0
        ids = [uuid.uuid4().hex for _ in texts]
        self._collection.add(
            ids=ids,
            embeddings=self.embedder.embed(texts),
            documents=texts,
            metadatas=metadatas,
        )
        return len(texts)

    def ingest_chunks(self, chunks: Iterable[Any], matter: str = "general") -> int:
        """Embed and store chunks. Returns the number actually stored."""
        return self.add(*prepare_chunks(chunks, matter))

    def query_raw(
        self,
        query_embedding: list[float],
        n_results: int,
        where: dict | None = None,
    ) -> list[dict]:
        """Run a dense query and return hits. Shared by the derived backends."""
        count = self._collection.count()
        if count == 0:
            return []

        res = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=max(1, min(n_results, count)),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        ids = (res.get("ids") or [[]])[0]

        return [
            make_hit(
                ids[i] if i < len(ids) else None,
                1.0 - float(dists[i]) if i < len(dists) else 0.0,
                docs[i],
                metas[i],
            )
            for i in range(len(docs))
        ]

    def search(
        self,
        query: str,
        top_k: int = 5,
        wing: str | None = None,
        matter: str | None = None,
    ) -> list[dict]:
        matter_key = resolve_matter_key(wing, matter)
        where = {"matter_key": matter_key} if matter_key else None
        return self.query_raw(self.embedder.embed_query(query), top_k, where)

    def count(self) -> int:
        return self._collection.count()

    def fetch_ids(self, where: dict | None = None) -> list[str]:
        """IDs of the matching chunks, without documents or embeddings."""
        return self._collection.get(where=where, include=[]).get("ids") or []

    def fetch(self, where: dict | None = None) -> tuple[list[str], list[str], list[dict]]:
        """Return (ids, documents, metadatas) for the matching corpus."""
        got = self._collection.get(where=where, include=["documents", "metadatas"])
        return got.get("ids") or [], got.get("documents") or [], got.get("metadatas") or []

    def cosine_for(self, query_embedding: list[float], ids: list[str]) -> dict[str, float]:
        return cosine_lookup(self._collection, query_embedding, ids)

    def list_matters(self) -> list[str]:
        metas = self._collection.get(include=["metadatas"]).get("metadatas") or []
        seen: dict[str, bool] = {}
        for meta in metas:
            if meta and meta.get("matter"):
                seen[meta["matter"]] = True
        return list(seen)

    def clear_matter(self, matter: str) -> int:
        ids = self._collection.get(where={"matter_key": normalise_matter(matter)}).get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def clear_all(self) -> int:
        ids = self._collection.get().get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def status(self) -> dict[str, Any]:
        metas = self._collection.get(include=["metadatas"]).get("metadatas") or []
        wing_detail: dict[str, dict] = {}
        for meta in metas:
            if not meta:
                continue
            wing = f"wing_{meta.get('matter_key', 'general')}"
            wing_detail.setdefault(wing, {}).setdefault(meta.get("section") or "(unsectioned)", {})
        return {
            "palace_path": self.persist_dir,
            "total_chunks": self._collection.count(),
            "wings": list(wing_detail),
            "wing_detail": wing_detail,
        }
