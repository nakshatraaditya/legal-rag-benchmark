from __future__ import annotations

import pytest

from legal_rag.retrieval.embedder import HashingEmbedder
from legal_rag.retrieval.flat import FlatRetriever
from legal_rag.retrieval.hybrid import HybridRetriever

# Backends buildable without downloading a model or reaching a network.
LOCAL_BACKENDS = {
    "flat": FlatRetriever,
    "hybrid": HybridRetriever,
}


@pytest.fixture
def chunks():
    return [
        {
            "text": "The Tenant shall pay an annual rent of 36,000, payable monthly in advance.",
            "filename": "lease.pdf",
            "section": "3. Rent",
        },
        {
            "text": "The Liability Cap for Module A (the Cloud Hosting Module) shall be 500,000.",
            "filename": "msa.pdf",
            "section": "6.6 Module Liability Cap",
        },
        {
            "text": "The Liability Cap for Module B (the Data Analytics Module) shall be 250,000.",
            "filename": "msa.pdf",
            "section": "7.6 Module Liability Cap",
        },
    ]


@pytest.fixture(params=sorted(LOCAL_BACKENDS))
def backend_name(request):
    return request.param


@pytest.fixture
def retriever(backend_name, tmp_path):
    return LOCAL_BACKENDS[backend_name](
        persist_dir=tmp_path / "store",
        collection_name=f"test_{backend_name}",
        embedder=HashingEmbedder(dim=128),
    )
