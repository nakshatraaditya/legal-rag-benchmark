"""Every backend must satisfy the same contract — that is what makes the eval fair."""
from __future__ import annotations

import pytest

from legal_rag.retrieval.base import Retriever

HIT_KEYS = {"id", "score", "document", "text", "metadata"}


def test_satisfies_protocol(retriever):
    assert isinstance(retriever, Retriever)


def test_ingest_returns_stored_count(retriever, chunks):
    assert retriever.ingest_chunks(chunks, matter="Acme Lease") == 3


def test_ingest_skips_blank_chunks(retriever):
    stored = retriever.ingest_chunks(
        [{"text": "real content here"}, {"text": "   "}, {"text": ""}, {}],
        matter="general",
    )
    assert stored == 1


def test_search_on_empty_index_returns_empty(retriever):
    assert retriever.search("anything at all", top_k=5) == []


def test_hit_shape(retriever, chunks):
    retriever.ingest_chunks(chunks, matter="Acme Lease")
    hits = retriever.search("annual rent payable monthly", top_k=3, matter="Acme Lease")
    assert hits
    for hit in hits:
        assert set(hit) >= HIT_KEYS
        assert hit["document"] == hit["text"]
        assert isinstance(hit["score"], float)
        # Score must be cosine similarity, not a distance or a fusion value,
        # or `retrieval.min_score` would mean something different per backend.
        assert -1.0 <= hit["score"] <= 1.0
        assert hit["metadata"]["matter"] == "Acme Lease"


def test_search_ranks_relevant_chunk_first(retriever, chunks):
    retriever.ingest_chunks(chunks, matter="Acme Lease")
    hits = retriever.search("annual rent payable monthly in advance", top_k=3, matter="Acme Lease")
    assert "rent" in hits[0]["text"].lower()


@pytest.mark.parametrize("scope", ["matter", "wing"])
def test_search_is_scoped(retriever, chunks, scope):
    retriever.ingest_chunks(chunks[:1], matter="Acme Lease")
    retriever.ingest_chunks(chunks[1:], matter="Globex MSA")

    kwargs = {"matter": "Globex MSA"} if scope == "matter" else {"wing": "wing_globex_msa"}
    hits = retriever.search("liability cap", top_k=5, **kwargs)

    assert hits
    assert {h["metadata"]["matter"] for h in hits} == {"Globex MSA"}


def test_list_matters(retriever, chunks):
    retriever.ingest_chunks(chunks[:1], matter="Acme Lease")
    retriever.ingest_chunks(chunks[1:], matter="Globex MSA")
    assert sorted(retriever.list_matters()) == ["Acme Lease", "Globex MSA"]


def test_clear_matter_leaves_others(retriever, chunks):
    retriever.ingest_chunks(chunks[:1], matter="Acme Lease")
    retriever.ingest_chunks(chunks[1:], matter="Globex MSA")

    assert retriever.clear_matter("Acme Lease") == 1
    assert retriever.list_matters() == ["Globex MSA"]
    assert retriever.status()["total_chunks"] == 2


def test_clear_all(retriever, chunks):
    retriever.ingest_chunks(chunks, matter="Acme Lease")
    assert retriever.clear_all() == 3
    assert retriever.status()["total_chunks"] == 0


def test_status_shape(retriever, chunks):
    retriever.ingest_chunks(chunks, matter="Acme Lease")
    status = retriever.status()
    assert status["total_chunks"] == 3
    assert status["wings"] == ["wing_acme_lease"]


def test_kg_methods_are_stubbed(retriever):
    assert retriever.kg_available() is False
    assert retriever.kg_parties("x") == []
    assert retriever.kg_effective_date("x") is None
    assert retriever.kg_termination_date("x") is None
    assert retriever.kg_matter_summary("x") is None
