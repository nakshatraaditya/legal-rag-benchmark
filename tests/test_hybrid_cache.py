"""The hybrid backend caches its BM25 index per matter instead of rebuilding per query."""
from __future__ import annotations

from legal_rag.retrieval import base
from legal_rag.retrieval.embedder import HashingEmbedder
from legal_rag.retrieval.hybrid import HybridRetriever


def _make(tmp_path):
    return HybridRetriever(
        persist_dir=tmp_path / "store", collection_name="cache", embedder=HashingEmbedder(dim=128)
    )


def test_index_built_once_per_matter(tmp_path, chunks, monkeypatch):
    r = _make(tmp_path)
    r.ingest_chunks(chunks, matter="Acme")
    builds = []
    original = base.BM25Index.__init__

    def counting(self, ids, docs):
        builds.append(len(docs))
        original(self, ids, docs)

    monkeypatch.setattr(base.BM25Index, "__init__", counting)
    for q in ["annual rent", "liability cap module", "data analytics"]:
        r.search(q, top_k=2, matter="Acme")
    assert builds == [3]


def test_ingest_and_clear_invalidate_the_cache(tmp_path, chunks):
    r = _make(tmp_path)
    r.ingest_chunks(chunks[:1], matter="Acme")
    assert r.search("liability cap", top_k=3, matter="Acme")[0]["metadata"]["section"] == "3. Rent"

    r.ingest_chunks(chunks[1:], matter="Acme")
    sections = {h["metadata"]["section"] for h in r.search("liability cap", top_k=3, matter="Acme")}
    assert "6.6 Module Liability Cap" in sections

    r.clear_matter("Acme")
    assert r.search("liability cap", top_k=3, matter="Acme") == []


def test_cached_ranks_match_uncached(chunks):
    ids = [str(i) for i in range(len(chunks))]
    docs = [c["text"] for c in chunks]
    index = base.BM25Index(ids, docs)
    for q in ["rent payable", "liability cap", "module b analytics", "nothing matches xyz"]:
        assert index.ranks(q) == base.bm25_ranks(ids, docs, q)


def test_same_size_change_from_another_process_invalidates_the_cache(tmp_path, chunks):
    """Another writer replaces one chunk with another: the count is unchanged,
    but the cached BM25 index must still be rebuilt."""
    reader = _make(tmp_path)
    reader.ingest_chunks(chunks[:2], matter="Acme")
    reader.search("anything", top_k=3, matter="Acme")  # warm the cache

    writer = _make(tmp_path)  # stands in for a second process on the same store
    writer.clear_matter("Acme")
    writer.ingest_chunks([chunks[0], chunks[2]], matter="Acme")
    assert reader.dense.count() == 2

    expected = {c["text"] for c in (chunks[0], chunks[2])}
    index, _ = reader._bm25_for({"matter_key": "acme"})
    assert set(index.docs) == expected
