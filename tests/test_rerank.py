"""Reranking logic, tested with a stub cross-encoder so it stays offline and fast."""
from __future__ import annotations

import pytest

from legal_rag.retrieval.base import Retriever
from legal_rag.retrieval.embedder import HashingEmbedder
from legal_rag.retrieval.rerank import RerankRetriever


class StubCrossEncoder:
    """Scores a pair by how many query words appear in the chunk."""

    def __init__(self):
        self.calls = []

    def predict(self, pairs):
        self.calls.append(pairs)
        scores = []
        for query, text in pairs:
            words = set(query.lower().split())
            scores.append(float(sum(1 for w in words if w in text.lower())))
        return scores


@pytest.fixture
def retriever(tmp_path):
    r = RerankRetriever(
        persist_dir=tmp_path / "store",
        collection_name="test_rerank",
        embedder=HashingEmbedder(dim=128),
        candidates=10,
    )
    r._cross_encoder = StubCrossEncoder()
    return r


@pytest.fixture
def clauses():
    return [
        {"text": "The Liability Cap for Module A (the Cloud Hosting Module) is 500,000.",
         "filename": "msa.pdf", "section": "6.6"},
        {"text": "The Liability Cap for Module B (the Data Analytics Module) is 250,000.",
         "filename": "msa.pdf", "section": "7.6"},
        {"text": "Governing law of this agreement is England and Wales.",
         "filename": "msa.pdf", "section": "15"},
    ]


def test_satisfies_protocol(retriever):
    assert isinstance(retriever, Retriever)


def test_reranking_reorders_the_dense_shortlist(retriever, clauses):
    retriever.ingest_chunks(clauses, matter="msa")
    hits = retriever.search("Data Analytics Module liability cap", top_k=2, matter="msa")
    assert "Data Analytics" in hits[0]["text"]


def test_score_stays_cosine_and_rerank_is_separate(retriever, clauses):
    """`min_score` must mean the same thing here as in every other backend."""
    retriever.ingest_chunks(clauses, matter="msa")
    hits = retriever.search("liability cap", top_k=3, matter="msa")
    for hit in hits:
        assert -1.0 <= hit["score"] <= 1.0
        assert "rerank" in hit
    # The cross-encoder ordering is not the cosine ordering.
    assert [h["rerank"] for h in hits] == sorted((h["rerank"] for h in hits), reverse=True)


def test_shortlist_is_at_least_candidates_deep(retriever, clauses):
    retriever.ingest_chunks(clauses, matter="msa")
    retriever.search("liability", top_k=1, matter="msa")
    # One predict() call, scoring the whole shortlist rather than just top_k.
    assert len(retriever._cross_encoder.calls) == 1
    assert len(retriever._cross_encoder.calls[0]) == 3


def test_empty_index_returns_empty_without_calling_the_model(retriever):
    assert retriever.search("anything", top_k=5) == []
    assert retriever._cross_encoder.calls == []


def test_matter_scoping_is_respected(retriever, clauses):
    retriever.ingest_chunks(clauses[:2], matter="msa")
    retriever.ingest_chunks(clauses[2:], matter="other")
    hits = retriever.search("liability cap", top_k=5, matter="msa")
    assert {h["metadata"]["matter"] for h in hits} == {"msa"}


def test_ties_break_deterministically(tmp_path, clauses):
    """Two indexes over identical data must not rank differently."""
    results = []
    for name in ("a", "b"):
        r = RerankRetriever(tmp_path / name, f"tie_{name}", HashingEmbedder(dim=128), candidates=10)
        # Constant score: every pair ties, so only the tiebreak decides order.
        r._cross_encoder = type("Flat", (), {"predict": lambda self, pairs: [1.0] * len(pairs)})()
        r.ingest_chunks(clauses, matter="msa")
        results.append([h["text"] for h in r.search("cap", top_k=3, matter="msa")])
    assert results[0] == results[1]


def test_cross_encoder_is_not_loaded_during_ingest(tmp_path, clauses):
    """Ingestion must not pay for a model it never uses."""
    r = RerankRetriever(tmp_path / "lazy", "lazy", HashingEmbedder(dim=128))
    r.ingest_chunks(clauses, matter="msa")
    assert r._cross_encoder is None
