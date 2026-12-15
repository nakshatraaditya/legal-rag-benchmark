"""
FastAPI web application for Legal RAG.
Serves the chat UI and file upload endpoints.
All requests are local — nothing leaves the machine.
"""
from __future__ import annotations

import contextlib
import logging
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

_TEMPLATES_DIR = Path(__file__).parent / "templates"
logger = logging.getLogger(__name__)

ALLOWED_SUFFIXES = (".pdf", ".docx", ".txt")
MAX_UPLOAD_BYTES = int(os.getenv("LEGAL_RAG_MAX_UPLOAD_MB", "50")) * 1024 * 1024
MAX_TOP_K = 50
_CHUNK = 1024 * 1024
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_WILDCARD_BINDS = frozenset({"", "0.0.0.0", "::"})


def _hostname(host_header: str | None) -> str | None:
    """Hostname part of a Host header, lower-cased, without port or brackets."""
    if not host_header:
        return None
    try:
        return urlsplit(f"//{host_header}").hostname
    except ValueError:
        return None


def trusted_hosts(extra: Iterable[str] = ()) -> frozenset[str]:
    """Loopback names, plus ``extra`` and ``LEGAL_RAG_ALLOWED_HOSTS`` (comma-separated)."""
    names = set(LOCAL_HOSTS)
    names.update(extra)
    names.update(os.getenv("LEGAL_RAG_ALLOWED_HOSTS", "").split(","))
    return frozenset(n.strip().strip("[]").lower() for n in names if n.strip() not in _WILDCARD_BINDS)


def _parse_top_k(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        top_k = int(value)
    except (TypeError, ValueError):
        raise HTTPException(400, "top_k must be an integer") from None
    if not 1 <= top_k <= MAX_TOP_K:
        raise HTTPException(400, f"top_k must be between 1 and {MAX_TOP_K}")
    return top_k


def create_app(
    config_path: str | Path | None = None, allowed_hosts: Iterable[str] = ()
) -> FastAPI:
    """Build the app. ``allowed_hosts`` adds names to the loopback Host allowlist."""
    if config_path:
        os.environ["LEGAL_RAG_CONFIG"] = str(config_path)

    app = FastAPI(title="Legal RAG", docs_url=None, redoc_url=None)
    hosts = trusted_hosts(allowed_hosts)

    @app.middleware("http")
    async def same_origin_writes(request: Request, call_next):
        """Refuse requests from other websites.

        1. Host must be a trusted name. Otherwise a DNS-rebinding page
           (attacker.example re-resolved to 127.0.0.1) would be same-origin
           with this server: its Origin and Host would match, and it could read
           and change the user's documents. Checked on every method, since GETs
           return private data.
        2. State-changing requests must come from this origin. Any page open
           in the user's browser can POST here (a multipart upload needs no
           CORS preflight), and browsers always send Origin on such requests.
        """
        if _hostname(request.headers.get("host")) not in hosts:
            return JSONResponse({"detail": "untrusted Host header"}, status_code=400)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        return await call_next(request)

    # Lazy-init RAG (avoids loading models at import time)
    from legal_rag.retrieval.retriever import LegalRAG
    rag = LegalRAG(config_path=config_path)

    # ── Routes ────────────────────────────────────────────────────────────────

    @app.get("/", response_class=HTMLResponse)
    async def index():
        html_path = _TEMPLATES_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/status")
    async def api_status():
        return rag.status()

    @app.post("/api/ingest")
    async def api_ingest(
        file: UploadFile = File(...),
        matter: str = Form("general"),
    ):
        filename = Path(file.filename or "").name
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(400, f"Unsupported file type {suffix or '(none)'}; use {ALLOWED_SUFFIXES}")

        # Stream to disk with a size cap instead of trusting the client.
        written = 0
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            while chunk := await file.read(_CHUNK):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    break
                tmp.write(chunk)

        try:
            if written > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
            if written == 0:
                raise HTTPException(400, "Uploaded file is empty")
            result = rag.ingest(tmp_path, matter=matter, original_filename=filename)
            result["original_filename"] = filename
            return JSONResponse(result)
        except HTTPException:
            raise
        except Exception as exc:
            # Log the detail locally; don't echo internals to the client.
            logger.exception("ingest failed for %s", filename)
            raise HTTPException(500, f"Could not ingest {filename}: {type(exc).__name__}") from exc
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)

    @app.post("/api/query")
    async def api_query(body: dict[str, Any]):
        question = str(body.get("question") or "").strip()
        matter = body.get("matter") or None
        top_k = _parse_top_k(body.get("top_k"))

        if not question:
            raise HTTPException(400, "question is required")

        result = rag.query(question, matter=matter, top_k=top_k)
        return JSONResponse(result)

    @app.post("/api/query/stream")
    async def api_query_stream(body: dict[str, Any]):
        question = str(body.get("question") or "").strip()
        matter = body.get("matter") or None

        if not question:
            raise HTTPException(400, "question is required")

        def token_generator():
            yield from rag.stream_query(question, matter=matter)

        return StreamingResponse(token_generator(), media_type="text/plain")

    @app.get("/api/matters")
    async def api_matters():
        return {"matters": rag.palace.list_matters()}

    @app.post("/api/clear")
    async def api_clear(body: dict[str, Any] | None = None):
        """Delete one matter, or everything when ``{"all": true}`` is sent explicitly.

        An empty body used to wipe every matter; now it is rejected.
        """
        body = body or {}
        matter = body.get("matter") or None
        if matter:
            return {"deleted": rag.palace.clear_matter(matter)}
        if body.get("all") is True:
            return {"deleted": rag.palace.clear_all()}
        raise HTTPException(400, 'Send {"matter": "<name>"} or {"all": true}')

    @app.get("/api/diagnose")
    async def api_diagnose():
        """Check all dependencies and return what's missing."""
        checks = {}
        for pkg in ["pdfplumber", "docx", "chromadb", "sentence_transformers", "fastapi", "httpx"]:
            try:
                __import__(pkg)
                checks[pkg] = "ok"
            except ImportError as e:
                checks[pkg] = f"MISSING — {e}"
        return {"dependencies": checks}

    return app
