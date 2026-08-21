"""
FastAPI web application for Legal RAG.
Serves the chat UI and file upload endpoints.
All requests are local — nothing leaves the machine.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

_TEMPLATES_DIR = Path(__file__).parent / "templates"


def create_app(config_path: str | Path | None = None) -> FastAPI:
    if config_path:
        os.environ["LEGAL_RAG_CONFIG"] = str(config_path)

    app = FastAPI(title="Legal RAG", docs_url=None, redoc_url=None)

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
        suffix = Path(file.filename).suffix.lower()
        if suffix not in (".pdf", ".docx", ".txt"):
            raise HTTPException(400, f"Unsupported file type: {suffix}")

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        try:
            result = rag.ingest(tmp_path, matter=matter, original_filename=file.filename)
            result["original_filename"] = file.filename
            return JSONResponse(result)
        except Exception as exc:
            raise HTTPException(500, str(exc)) from exc
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)

    @app.post("/api/query")
    async def api_query(body: dict[str, Any]):
        question = body.get("question", "").strip()
        matter = body.get("matter") or None
        top_k = body.get("top_k") or None

        if not question:
            raise HTTPException(400, "question is required")

        result = rag.query(question, matter=matter, top_k=top_k)
        return JSONResponse(result)

    @app.post("/api/query/stream")
    async def api_query_stream(body: dict[str, Any]):
        question = body.get("question", "").strip()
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
        matter = (body or {}).get("matter") or None
        deleted = rag.palace.clear_matter(matter) if matter else rag.palace.clear_all()
        return {"deleted": deleted}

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
