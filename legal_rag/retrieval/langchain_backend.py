from __future__ import annotations

import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .base import (
    KnowledgeGraphStubs,
    make_hit,
    normalise_matter,
    prepare_chunks,
    resolve_matter_key,
)


def _build_embeddings(model_name: str, device: str):
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:  # older LangChain installs
        from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )


class LangChainRetriever(KnowledgeGraphStubs):
    def __init__(
        self,
        persist_dir: str | Path,
        collection_name: str = "legal_docs_langchain",
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        distance: str = "cosine",
    ):
        from langchain_chroma import Chroma

        self.persist_dir = str(persist_dir)
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embeddings = _build_embeddings(model_name, device)
        self.store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_dir,
            collection_metadata={"hnsw:space": distance},
        )

    def ingest_chunks(self, chunks: Iterable[Any], matter: str = "general") -> int:
        texts, metadatas = prepare_chunks(chunks, matter)
        if not texts:
            return 0
        self.store.add_texts(
            texts=texts,
            metadatas=metadatas,
            ids=[uuid.uuid4().hex for _ in texts],
        )
        return len(texts)

    def search(
        self,
        query: str,
        top_k: int = 5,
        wing: str | None = None,
        matter: str | None = None,
    ) -> list[dict]:
        matter_key = resolve_matter_key(wing, matter)
        where = {"matter_key": matter_key} if matter_key else None
        results = self.store.similarity_search_with_score(query, k=top_k, filter=where)

        hits = []
        for doc, distance in results:
            metadata = dict(doc.metadata or {})
            hits.append(
                # Chroma returns cosine distance; the shared contract wants similarity.
                make_hit(doc.id or metadata.get("id"), 1.0 - float(distance), doc.page_content, metadata)
            )
        return hits

    def _all_metadatas(self) -> list[dict]:
        got = self.store.get(include=["metadatas"])
        return [m for m in (got.get("metadatas") or []) if m]

    def list_matters(self) -> list[str]:
        seen: dict[str, bool] = {}
        for meta in self._all_metadatas():
            if meta.get("matter"):
                seen[meta["matter"]] = True
        return list(seen)

    def clear_matter(self, matter: str) -> int:
        ids = self.store.get(where={"matter_key": normalise_matter(matter)}).get("ids") or []
        if ids:
            self.store.delete(ids=ids)
        return len(ids)

    def clear_all(self) -> int:
        ids = self.store.get().get("ids") or []
        if ids:
            self.store.delete(ids=ids)
        return len(ids)

    def status(self) -> dict[str, Any]:
        metas = self._all_metadatas()
        wing_detail: dict[str, dict] = {}
        for meta in metas:
            wing = f"wing_{meta.get('matter_key', 'general')}"
            wing_detail.setdefault(wing, {}).setdefault(meta.get("section") or "(unsectioned)", {})
        return {
            "palace_path": self.persist_dir,
            "total_chunks": len(metas),
            "wings": list(wing_detail),
            "wing_detail": wing_detail,
        }
