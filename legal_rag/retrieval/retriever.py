"""The RAG orchestrator: ingest documents, retrieve chunks, generate cited answers."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..config import get_llm_config, load_config
from ..ingest import chunk_document, parse_docx, parse_pdf
from ..ingest.tokens import get_token_counter, model_token_limit
from ..llm import BaseLLM, get_llm
from ..prompts.legal_prompts import build_rag_prompt, build_summary_prompt
from . import build_retriever

NO_DOCUMENTS = "No relevant documents found. Please ingest documents first."
NO_ANSWER = "The provided documents do not contain information to answer this question."

_KG_PARTY_KEYWORDS = frozenset([
    "who are the parties", "party to", "who signed", "signatories",
    "who is involved", "parties to", "who are parties",
])
_KG_DATE_KEYWORDS = frozenset([
    "effective date", "when does it start", "commencement date",
    "when was it signed", "start date", "when is it effective",
    "date of agreement", "agreement date",
])
_KG_EXPIRY_KEYWORDS = frozenset([
    "termination date", "expiry date", "expiration date",
    "when does it end", "end date", "when does it expire",
])


class LegalRAG:
    def __init__(self, config_path: str | Path | None = None):
        self.cfg = load_config(config_path)
        self._retriever: Any = None
        self._llm: BaseLLM | None = None

    @property
    def retriever(self):
        if self._retriever is None:
            self._retriever = build_retriever(self.cfg)
        return self._retriever

    # Historical name, kept so existing scripts and the CLI keep working.
    @property
    def palace(self):
        return self.retriever

    @property
    def llm(self) -> BaseLLM:
        if self._llm is None:
            self._llm = get_llm(get_llm_config(self.cfg))
        return self._llm

    def ingest(
        self,
        file_path: str | Path,
        matter: str = "general",
        original_filename: str | None = None,
    ) -> dict[str, Any]:
        path = Path(file_path)
        suffix = path.suffix.lower()
        display_name = original_filename or path.name

        if suffix == ".pdf":
            doc = parse_pdf(path)
        elif suffix in (".docx", ".doc"):
            doc = parse_docx(path)
        elif suffix == ".txt":
            doc = {
                "source": str(path),
                "filename": path.name,
                "full_text": path.read_text(encoding="utf-8", errors="replace"),
            }
        else:
            raise ValueError(f"Unsupported file type: {suffix}. Supported: .pdf .docx .txt")

        doc["filename"] = display_name
        doc["source"] = display_name

        ing_cfg = self.cfg.get("ingestion", {})
        model = self.cfg.get("embeddings", {}).get("model", "all-MiniLM-L6-v2")
        # Never emit a chunk the embedder would truncate: the dropped tail
        # would be stored but never embedded, so it could never be retrieved.
        limit = model_token_limit(model)
        chunks = chunk_document(
            doc,
            chunk_size=min(ing_cfg.get("chunk_size", 220), limit),
            chunk_overlap=ing_cfg.get("chunk_overlap", 40),
            count_tokens=get_token_counter(model),
        )
        for chunk in chunks:
            chunk.filename = display_name
            chunk.source = display_name

        stored = self.retriever.ingest_chunks(chunks, matter=matter)
        return {"file": display_name, "matter": matter, "chunks_stored": stored, "status": "ok"}

    def _kg_quick_answer(self, question: str, matter: str) -> str | None:
        """Answer directly from the knowledge graph when it holds the fact."""
        if not self.retriever.kg_available():
            return None
        q = question.lower()
        if any(kw in q for kw in _KG_PARTY_KEYWORDS):
            parties = self.retriever.kg_parties(matter)
            if parties:
                return f"The parties to this matter are: {', '.join(dict.fromkeys(parties))}."
        if any(kw in q for kw in _KG_DATE_KEYWORDS):
            date = self.retriever.kg_effective_date(matter)
            if date:
                return f"The effective date is {date}."
        if any(kw in q for kw in _KG_EXPIRY_KEYWORDS):
            date = self.retriever.kg_termination_date(matter)
            if date:
                return f"The termination / expiry date is {date}."
        return None

    def _wing_for(self, matter: str | None) -> str | None:
        if not matter or not self.cfg.get("retrieval", {}).get("use_palace_structure", True):
            return None
        return f"wing_{matter.lower().replace(' ', '_').replace('-', '_')}"

    def _retrieve(
        self,
        question: str,
        matter: str | None,
        top_k: int | None,
    ) -> tuple[list[dict], str | None]:
        """Retrieve and threshold chunks. Returns (hits, refusal) — one is always empty."""
        ret_cfg = self.cfg.get("retrieval", {})
        k = top_k or ret_cfg.get("top_k", 5)
        min_score = ret_cfg.get("min_score", 0.25)

        hits = self.retriever.search(question, top_k=k, wing=self._wing_for(matter))
        if not hits:
            # Distinguish an empty index from a question the corpus cannot answer.
            empty = self.retriever.status().get("total_chunks", 0) == 0
            return [], NO_DOCUMENTS if empty else NO_ANSWER

        relevant = [h for h in hits if h.get("score", 0.0) >= min_score]
        if not relevant:
            return [], NO_ANSWER
        return relevant, None

    def _prompt_for(self, question: str, hits: list[dict], matter: str | None) -> str:
        kg_summary = self.retriever.kg_matter_summary(matter) if matter else None
        return build_rag_prompt(question, hits, matter=matter or "", kg_summary=kg_summary)

    def query(
        self,
        question: str,
        matter: str | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        if matter:
            kg_answer = self._kg_quick_answer(question, matter)
            if kg_answer:
                return {
                    "answer": kg_answer,
                    "sources": [{
                        "filename": "KnowledgeGraph",
                        "section": "entity extraction",
                        "score": 1.0,
                        "matter": matter,
                    }],
                    "question": question,
                    "source_type": "knowledge_graph",
                }

        hits, refusal = self._retrieve(question, matter, top_k)
        if refusal:
            return {
                "answer": refusal,
                "sources": [],
                "question": question,
                "source_type": "semantic_search",
            }

        answer = self.llm.complete(self._prompt_for(question, hits, matter))
        return {
            "answer": answer.strip(),
            "sources": [
                {
                    "filename": h["metadata"].get("filename", ""),
                    "section": h["metadata"].get("section", ""),
                    "score": h["score"],
                    "matter": h["metadata"].get("matter", ""),
                }
                for h in hits
            ],
            "question": question,
            "source_type": "semantic_search",
        }

    def stream_query(
        self,
        question: str,
        matter: str | None = None,
        top_k: int | None = None,
    ) -> Iterator[str]:
        if matter:
            kg_answer = self._kg_quick_answer(question, matter)
            if kg_answer:
                yield kg_answer
                return

        hits, refusal = self._retrieve(question, matter, top_k)
        if refusal:
            yield refusal
            return

        yield from self.llm.stream(self._prompt_for(question, hits, matter))

    def summarise(self, file_path: str | Path) -> str:
        path = Path(file_path)
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            doc = parse_pdf(path)
        elif suffix in (".docx", ".doc"):
            doc = parse_docx(path)
        else:
            raise ValueError(f"Unsupported: {suffix}")
        return self.llm.complete(build_summary_prompt(doc["full_text"], doc_name=path.name)).strip()

    def status(self) -> dict[str, Any]:
        return {
            "llm_backend": self.cfg["llm"]["backend"],
            "llm_reachable": self.llm.health_check(),
            "retrieval_backend": self.cfg.get("retrieval", {}).get("backend", "palace"),
            **self.retriever.status(),
        }
