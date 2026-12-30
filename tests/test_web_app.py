"""Web API input handling, with the RAG engine stubbed out (no models, no network)."""
from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402


class FakePalace:
    def __init__(self):
        self.cleared = []

    def clear_matter(self, matter):
        self.cleared.append(matter)
        return 3

    def clear_all(self):
        self.cleared.append("*")
        return 10

    def list_matters(self):
        return ["acme"]


class FakeRAG:
    def __init__(self, config_path=None):
        self.palace = FakePalace()
        self.ingested = []
        self.queries = []

    def status(self):
        return {"ok": True}

    def ingest(self, path, matter, original_filename):
        if original_filename.startswith("boom"):
            raise RuntimeError("secret internal path /home/user/x")
        self.ingested.append((original_filename, matter))
        return {"chunks": 1}

    def query(self, question, matter=None, top_k=None):
        self.queries.append((question, matter, top_k))
        return {"answer": "ok"}


@pytest.fixture
def app_and_rag(monkeypatch):
    holder = {}

    def factory(config_path=None):
        holder["rag"] = FakeRAG(config_path)
        return holder["rag"]

    monkeypatch.setitem(sys.modules, "legal_rag.retrieval.retriever",
                        types.SimpleNamespace(LegalRAG=factory))
    from legal_rag.web import app as web

    monkeypatch.setattr(web, "MAX_UPLOAD_BYTES", 1024)
    client = TestClient(web.create_app(allowed_hosts=["testserver"]))
    return client, holder["rag"]


def test_upload_rejects_unsupported_type(app_and_rag):
    client, _ = app_and_rag
    r = client.post("/api/ingest", files={"file": ("evil.exe", b"MZ")})
    assert r.status_code == 400


def test_upload_size_limit(app_and_rag):
    client, rag = app_and_rag
    r = client.post("/api/ingest", files={"file": ("big.txt", b"x" * 2048)})
    assert r.status_code == 413
    assert rag.ingested == []


def test_upload_strips_directories_from_filename(app_and_rag):
    client, rag = app_and_rag
    r = client.post("/api/ingest", files={"file": ("../../etc/nda.txt", b"hello")}, data={"matter": "m"})
    assert r.status_code == 200
    assert rag.ingested == [("nda.txt", "m")]


def test_ingest_errors_do_not_leak_internals(app_and_rag):
    client, _ = app_and_rag
    r = client.post("/api/ingest", files={"file": ("boom.txt", b"hello")})
    assert r.status_code == 500
    assert "/home/user" not in r.text


def test_top_k_validation(app_and_rag):
    client, rag = app_and_rag
    assert client.post("/api/query", json={"question": "q", "top_k": "lots"}).status_code == 400
    assert client.post("/api/query", json={"question": "q", "top_k": 10_000}).status_code == 400
    assert client.post("/api/query", json={"question": "q", "top_k": 5}).status_code == 200
    assert rag.queries == [("q", None, 5)]


def test_clear_requires_explicit_scope(app_and_rag):
    client, rag = app_and_rag
    assert client.post("/api/clear", json={}).status_code == 400
    assert rag.palace.cleared == []
    assert client.post("/api/clear", json={"matter": "acme"}).json() == {"deleted": 3}
    assert client.post("/api/clear", json={"all": True}).json() == {"deleted": 10}


def test_cross_origin_writes_refused(app_and_rag):
    client, rag = app_and_rag
    r = client.post("/api/clear", json={"all": True}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert rag.palace.cleared == []
    same = client.post("/api/clear", json={"all": True}, headers={"Origin": "http://testserver"})
    assert same.status_code == 200


def test_dns_rebinding_host_refused(app_and_rag):
    """A rebinding page has matching Origin and Host, both attacker-controlled."""
    client, rag = app_and_rag
    evil = {"Host": "attacker.example:8000", "Origin": "http://attacker.example:8000"}
    assert client.post("/api/clear", json={"all": True}, headers=evil).status_code == 400
    assert client.get("/api/status", headers={"Host": "attacker.example"}).status_code == 400
    assert rag.palace.cleared == []


def test_loopback_hosts_accepted(app_and_rag):
    client, _ = app_and_rag
    for host in ("localhost:8000", "127.0.0.1:8000", "[::1]:8000", "LOCALHOST"):
        assert client.get("/api/status", headers={"Host": host}).status_code == 200, host


def test_allowed_hosts_env(monkeypatch):
    from legal_rag.web.app import trusted_hosts

    monkeypatch.setenv("LEGAL_RAG_ALLOWED_HOSTS", "nas.lan, Box.Local")
    assert {"nas.lan", "box.local", "localhost"} <= trusted_hosts()
    assert "0.0.0.0" not in trusted_hosts(["0.0.0.0"])
