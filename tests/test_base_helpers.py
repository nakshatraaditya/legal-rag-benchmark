from __future__ import annotations

import pytest

from legal_rag.retrieval.base import (
    bm25_ranks,
    chunk_field,
    make_hit,
    normalise_matter,
    prepare_chunks,
    resolve_matter_key,
    rrf_fuse,
    where_clause,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Acme NDA 2026", "acme_nda_2026"),
        ("  Mixed-Case  ", "mixed_case"),
        ("!!!", "general"),
        ("", "general"),
        (None, "general"),
    ],
)
def test_normalise_matter(raw, expected):
    assert normalise_matter(raw) == expected


@pytest.mark.parametrize(
    "wing,matter,expected",
    [
        (None, "Acme Lease", "acme_lease"),
        ("wing_acme_lease", None, "acme_lease"),
        ("Acme Lease", None, "acme_lease"),
        # An explicit matter wins over a wing label.
        ("wing_other", "Acme Lease", "acme_lease"),
        (None, None, None),
    ],
)
def test_resolve_matter_key(wing, matter, expected):
    assert resolve_matter_key(wing, matter) == expected


def test_chunk_field_reads_dicts_and_objects():
    assert chunk_field({"text": "hello"}, "text", "content") == "hello"
    assert chunk_field({"content": "hi"}, "text", "content") == "hi"
    assert chunk_field({}, "text", default="fallback") == "fallback"

    obj = type("C", (), {"text": "attr value"})()
    assert chunk_field(obj, "text") == "attr value"


def test_prepare_chunks_builds_metadata_and_skips_blanks():
    texts, metas = prepare_chunks(
        [{"text": "Cap on liability terms", "filename": "a.pdf", "section": "14."}, {"text": "  "}],
        matter="Globex MSA",
    )
    assert texts == ["Cap on liability terms"]
    assert metas[0]["matter"] == "Globex MSA"
    assert metas[0]["matter_key"] == "globex_msa"
    assert metas[0]["filename"] == "a.pdf"
    assert metas[0]["section"] == "14."


def test_prepare_chunks_accepts_extra_metadata():
    _, metas = prepare_chunks([{"text": "body"}], matter="m", source_set="cuad")
    assert metas[0]["source_set"] == "cuad"


def test_make_hit_mirrors_text_and_rounds():
    hit = make_hit("id1", 0.123456, "body", {"a": 1})
    assert hit["document"] == hit["text"] == "body"
    assert hit["score"] == 0.1235


def test_where_clause_combines_only_when_needed():
    assert where_clause(None, None) is None
    assert where_clause({"a": 1}) == {"a": 1}
    assert where_clause({"a": 1}, None, {"b": 2}) == {"$and": [{"a": 1}, {"b": 2}]}


def test_rrf_fuse_rewards_agreement():
    dense = {"a": 1, "b": 2}
    sparse = {"b": 1, "c": 3}
    fused = rrf_fuse(dense, sparse, k=60)
    # b is ranked by both, so it must beat anything ranked by only one.
    assert fused["b"] > fused["a"] > fused["c"]


def test_bm25_ranks_skips_zero_scores():
    ids = ["1", "2", "3", "4", "5"]
    docs = [
        "annual rent payable monthly",
        "unrelated confidentiality clause",
        "governing law of England",
        "termination notice period",
        "deposit returned at the end",
    ]
    ranks = bm25_ranks(ids, docs, "annual rent")
    assert ranks["1"] == 1
    assert set(ranks) == {"1"}


def test_bm25_contributes_nothing_on_a_tiny_corpus():
    """A term in half the corpus gets non-positive IDF, which rank_bm25 floors to 0.

    So on a very small matter the hybrid backend degenerates to dense-only —
    worth knowing before reading a hybrid-vs-flat result on a two-chunk corpus.
    """
    ids = ["1", "2"]
    docs = ["annual rent payable monthly", "unrelated confidentiality clause"]
    assert bm25_ranks(ids, docs, "annual rent") == {}


def test_bm25_ranks_on_empty_corpus():
    assert bm25_ranks([], [], "anything") == {}
