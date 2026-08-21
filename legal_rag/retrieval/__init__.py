"""Retrieval backends and the factory that selects one from config."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import Embedder, Retriever

BACKENDS = ("flat", "hybrid", "rerank", "langchain", "palace")

__all__ = ["BACKENDS", "Embedder", "Retriever", "build_retriever"]


def build_retriever(cfg: dict[str, Any]) -> Retriever:
    """Construct the retrieval backend named by ``cfg['retrieval']['backend']``.

    Each backend keeps its own ChromaDB collection, so switching backends
    requires re-ingesting the documents into the new collection.
    """
    from ..config import palace_path

    backend = cfg.get("retrieval", {}).get("backend", "palace")
    if backend not in BACKENDS:
        raise ValueError(f"Unknown retrieval backend {backend!r}. Options: {', '.join(BACKENDS)}")

    emb_cfg = cfg.get("embeddings", {})
    model_name = emb_cfg.get("model", "all-MiniLM-L6-v2")
    device = emb_cfg.get("device", "cpu")
    persist_dir: Path = palace_path(cfg)
    collection = cfg["palace"]["collection"]

    if backend == "palace":
        from ..palace import PalaceManager

        return PalaceManager(
            palace_path=persist_dir,
            collection_name=collection,
            embedding_model=model_name,
            device=device,
        )

    if backend == "langchain":
        from .langchain_backend import LangChainRetriever

        return LangChainRetriever(
            persist_dir=persist_dir,
            collection_name=f"{collection}_langchain",
            model_name=model_name,
            device=device,
        )

    from .embedder import SentenceTransformerEmbedder

    embedder = SentenceTransformerEmbedder(model_name=model_name, device=device)

    if backend == "hybrid":
        from .hybrid import HybridRetriever

        return HybridRetriever(persist_dir, f"{collection}_hybrid", embedder)

    if backend == "rerank":
        from .rerank import RerankRetriever

        ret_cfg = cfg.get("retrieval", {})
        return RerankRetriever(
            persist_dir,
            f"{collection}_rerank",
            embedder,
            model_name=ret_cfg.get("rerank_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            candidates=ret_cfg.get("rerank_candidates", 50),
            device=device,
        )

    from .flat import FlatRetriever

    return FlatRetriever(persist_dir, f"{collection}_flat", embedder)
