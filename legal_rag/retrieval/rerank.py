"""Dense retrieval followed by cross-encoder reranking.

A bi-encoder embeds the query and each chunk independently, so it can only
measure whether two texts look alike in the abstract. That is exactly the wrong
tool for a corpus of near-identical clauses: on CUAD the right *document* is in
the top 7 about 69% of the time, but the right *clause* only 26% — the failure
is discrimination within a document, not finding the document.

A cross-encoder reads the query and the chunk together and scores the pair
directly. It is far too slow to run over a whole corpus, so it reranks a dense
shortlist: retrieve ``candidates`` chunks cheaply, then rescore those.

As with the RRF backend, the reported ``score`` stays dense cosine similarity so
one ``min_score`` threshold means the same thing everywhere; the cross-encoder
score is kept in ``rerank`` for inspection.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .base import Embedder, KnowledgeGraphStubs, make_hit
from .flat import FlatRetriever

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankRetriever(KnowledgeGraphStubs):
    def __init__(
        self,
        persist_dir: str | Path,
        collection_name: str = "legal_rag_rerank",
        embedder: Embedder | None = None,
        model_name: str = DEFAULT_MODEL,
        candidates: int = 50,
        device: str = "cpu",
        distance: str = "cosine",
    ):
        self.dense = FlatRetriever(persist_dir, collection_name, embedder, distance)
        self.model_name = model_name
        self.candidates = candidates
        self.device = device
        self._cross_encoder = None

    @property
    def cross_encoder(self):
        """Loaded lazily so ingestion never pays for the reranker."""
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder

            self._cross_encoder = CrossEncoder(self.model_name, device=self.device)
        return self._cross_encoder

    def ingest_chunks(self, chunks: Iterable[Any], matter: str = "general") -> int:
        return self.dense.ingest_chunks(chunks, matter)

    def list_matters(self) -> list[str]:
        return self.dense.list_matters()

    def clear_matter(self, matter: str) -> int:
        return self.dense.clear_matter(matter)

    def clear_all(self) -> int:
        return self.dense.clear_all()

    def status(self) -> dict[str, Any]:
        return self.dense.status()

    def search(
        self,
        query: str,
        top_k: int = 5,
        wing: str | None = None,
        matter: str | None = None,
    ) -> list[dict]:
        shortlist = self.dense.search(query, top_k=max(self.candidates, top_k), matter=matter, wing=wing)
        if not shortlist:
            return []

        scores = self.cross_encoder.predict([(query, hit["text"]) for hit in shortlist])
        # Rank by the cross-encoder, breaking ties on chunk text. Ids are
        # random per ingest, so tying on them would let two indexes over the
        # same corpus rank differently.
        order = sorted(
            range(len(shortlist)),
            key=lambda i: (-float(scores[i]), shortlist[i]["text"]),
        )

        hits = []
        for i in order[:top_k]:
            candidate = shortlist[i]
            hit = make_hit(candidate["id"], candidate["score"], candidate["text"], candidate["metadata"])
            hit["rerank"] = round(float(scores[i]), 5)
            hits.append(hit)
        return hits
