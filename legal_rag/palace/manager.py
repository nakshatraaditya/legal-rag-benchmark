from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

try:
    import chromadb
    from chromadb.config import Settings
except ImportError as e:
    raise ImportError("chromadb required: pip install chromadb") from e

try:
    from sentence_transformers import SentenceTransformer
except ImportError as e:
    raise ImportError("sentence-transformers required: pip install sentence-transformers") from e

# MemPalace — KnowledgeGraph + AAAK Dialect
try:
    from mempalace.dialect import Dialect
    from mempalace.knowledge_graph import KnowledgeGraph
    _MEMPALACE_AVAILABLE = True
except ImportError:
    _MEMPALACE_AVAILABLE = False
    KnowledgeGraph = None  # type: ignore
    Dialect = None          # type: ignore

import contextlib

from ..ingest.chunker import Chunk

_TOPIC_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(definition|defined term|means|\"[\w\s]+\" means)\b", re.I), "definitions"),
    (re.compile(r"\b(liabilit|indemnif|damages|consequential)\b", re.I), "liability-clauses"),
    (re.compile(r"\b(intellectual property|ip rights?|patent|copyright|trademark|trade secret)\b", re.I), "ip-rights"),
    (re.compile(r"\b(confidential|non-disclosure|nda|proprietary information)\b", re.I), "confidentiality"),
    (re.compile(r"\b(terminat|expir|end of term|cancell)\b", re.I), "termination"),
    (re.compile(r"\b(payment|fee|invoice|consideration|compensation|price)\b", re.I), "payment-terms"),
    (re.compile(r"\b(governing law|jurisdiction|dispute|arbitration|venue)\b", re.I), "governing-law"),
    (re.compile(r"\b(represent|warrant|covenant|guarantee)\b", re.I), "representations"),
    (re.compile(r"\b(force majeure|act of god|unforeseeable)\b", re.I), "force-majeure"),
    (re.compile(r"\b(assignment|transfer|novation|delegation)\b", re.I), "assignment"),
    (re.compile(r"\b(amendment|modification|waiver|change)\b", re.I), "amendments"),
    (re.compile(r"\b(notice|notification|communication)\b", re.I), "notices"),
    (re.compile(r"\b(party|parties|signator|execution)\b", re.I), "parties"),
    (re.compile(r"\b(WHEREAS|recital|background|preamble)\b", re.I), "recitals"),
    (re.compile(r"\b(schedule|exhibit|annex|appendix|attachment)\b", re.I), "schedules"),
    (re.compile(r"\b(scope|services|deliverable|statement of work|sow)\b", re.I), "scope-of-work"),
    (re.compile(r"\b(data|privacy|gdpr|ccpa|personal information|processing)\b", re.I), "data-privacy"),
    (re.compile(r"\b(employment|employee|contractor|independent|consultant)\b", re.I), "employment"),
    (re.compile(r"\b(compliance|regulatory|law|regulation|statute)\b", re.I), "compliance"),
]


def classify_topic(text: str) -> str:
    """Heuristically assign a room (legal topic) to a chunk of text."""
    scores: dict[str, int] = {}
    for pattern, topic in _TOPIC_PATTERNS:
        count = len(pattern.findall(text))
        if count:
            scores[topic] = scores.get(topic, 0) + count
    if scores:
        return max(scores, key=lambda t: scores[t])
    return "general"


def _sanitize_wing(name: str) -> str:
    """Convert matter name to a valid wing identifier."""
    slug = re.sub(r"[^\w\s-]", "", name.lower())
    slug = re.sub(r"[\s-]+", "_", slug.strip())
    return f"wing_{slug}"


class PalaceManager:
    """
    Manages document storage and retrieval using ChromaDB with palace structure.
    Compatible with MemPalace's storage layout.
    """

    def __init__(self, palace_path: str | Path, collection_name: str, embedding_model: str = "all-MiniLM-L6-v2", device: str = "cpu"):
        self.palace_path = Path(palace_path).expanduser()
        self.palace_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        # Local embedder
        self._embedder = SentenceTransformer(embedding_model, device=device)

        # ChromaDB client — fully local
        self._client = chromadb.PersistentClient(
            path=str(self.palace_path / "chromadb"),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # Palace index file: tracks wings and rooms
        self._index_path = self.palace_path / "palace_index.json"
        self._index = self._load_index()

        # MemPalace KnowledgeGraph — temporal entity-relationship graph
        # Stored at palace_path/knowledge_graph.sqlite3 (stays with the palace)
        if _MEMPALACE_AVAILABLE:
            self._kg = KnowledgeGraph(
                db_path=str(self.palace_path / "knowledge_graph.sqlite3")
            )
            self._dialect = Dialect()
        else:
            self._kg = None
            self._dialect = None

    # ── Index ──────────────────────────────────────────────────────────────────

    def _load_index(self) -> dict:
        if self._index_path.exists():
            with open(self._index_path) as f:
                return json.load(f)
        return {"wings": {}, "doc_count": 0}

    def _save_index(self) -> None:
        with open(self._index_path, "w") as f:
            json.dump(self._index, f, indent=2)

    def _register_chunk(self, wing: str, room: str, hall: str) -> None:
        self._index["wings"].setdefault(wing, {})
        self._index["wings"][wing].setdefault(room, {})
        self._index["wings"][wing][room][hall] = (
            self._index["wings"][wing][room].get(hall, 0) + 1
        )
        self._index["doc_count"] = self._index.get("doc_count", 0) + 1

    # ── Ingest ─────────────────────────────────────────────────────────────────

    def ingest_chunks(
        self,
        chunks: list[Chunk],
        matter: str = "general",
        hall: str = "hall_facts",
    ) -> int:
        from .kg_extractor import extract_entities

        wing = _sanitize_wing(matter)
        stored = 0

        # Batch embed (uses original text for accurate embeddings)
        texts = [c.text for c in chunks]
        embeddings = self._embedder.encode(texts, show_progress_bar=False).tolist()

        ids, embs, docs, metas = [], [], [], []
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            room = classify_topic(chunk.text)
            chunk_id = str(uuid.uuid4())

            # AAAK compression is lossy, so keep the original text as the stored
            # document and retain the compressed form alongside it.
            aaak = ""
            if self._dialect is not None:
                try:
                    aaak = self._dialect.compress(chunk.text)
                except Exception:
                    aaak = ""

            meta = {
                "wing": wing,
                "room": room,
                "hall": hall,
                "aaak": aaak,
                "section": chunk.section,
                "source": chunk.source,
                "filename": chunk.filename,
                "chunk_index": chunk.chunk_index,
                "matter": matter,
                **{k: str(v) for k, v in chunk.metadata.items()},
            }
            ids.append(chunk_id)
            embs.append(embedding)
            docs.append(chunk.text)
            metas.append(meta)
            self._register_chunk(wing, room, hall)
            stored += 1

            # KnowledgeGraph entity extraction (MemPalace)
            if self._kg is not None:
                entities, triples = extract_entities(
                    chunk.text,
                    filename=chunk.filename,
                    matter=matter,
                )
                for entity in entities:
                    with contextlib.suppress(Exception):
                        self._kg.add_entity(entity.name, entity_type=entity.entity_type)
                for triple in triples:
                    try:
                        kwargs: dict = {}
                        if triple.valid_from:
                            kwargs["valid_from"] = triple.valid_from
                        if triple.source_file:
                            kwargs["source_file"] = triple.source_file
                        self._kg.add_triple(
                            triple.subject, triple.predicate, triple.obj, **kwargs
                        )
                    except Exception:
                        pass

        if ids:
            self._collection.add(ids=ids, embeddings=embs, documents=docs, metadatas=metas)
            self._save_index()

        return stored

    # ── Search ─────────────────────────────────────────────────────────────────
    def search(
        self,
        query: str,
        top_k: int = 5,
        wing: str | None = None,
        matter: str | None = None,
    ) -> list[dict]:
        target = None
        if matter:
            target = _sanitize_wing(matter)
        elif wing:
            target = wing if wing.startswith("wing_") else _sanitize_wing(wing)
        where = {"wing": target} if target else None

        emb = self._embedder.encode(query).tolist()
        results = self._collection.query(
            query_embeddings=[emb],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]
        ids = (results.get("ids") or [[]])[0]

        chunks = []
        for i in range(len(docs)):
            dist = float(dists[i]) if i < len(dists) else 1.0
            chunks.append({
                "id": ids[i] if i < len(ids) else None,
                "score": round(1.0 - dist, 4),  # cosine distance -> similarity
                "document": docs[i],
                "text": docs[i],
                "metadata": metas[i] or {},
            })
        return chunks



    # ── Status ─────────────────────────────────────────────────────────────────

    def status(self) -> dict[str, Any]:
        count = self._collection.count()
        return {
            "palace_path": str(self.palace_path),
            "collection": self.collection_name,
            "total_chunks": count,
            "wings": list(self._index.get("wings", {}).keys()),
            "wing_detail": self._index.get("wings", {}),
        }

    def list_matters(self) -> list[str]:
        wings = list(self._index.get("wings", {}).keys())
        return [w.replace("wing_", "") for w in wings]

    # ── KnowledgeGraph queries (MemPalace) ─────────────────────────────────────

    def kg_available(self) -> bool:
        return self._kg is not None

    def kg_parties(self, matter: str) -> list[str]:
        """Return all parties extracted for this matter."""
        if self._kg is None:
            return []
        try:
            rels = self._kg.query_relationship("party_to") or []
            return [
                r["subject"] for r in rels
                if r.get("object") == matter or r.get("obj") == matter
            ]
        except Exception:
            return []

    def kg_effective_date(self, matter: str) -> str | None:
        """Return the effective date for this matter, if found."""
        if self._kg is None:
            return None
        try:
            rels = self._kg.query_relationship("effective_from") or []
            for r in rels:
                if r.get("subject") == matter:
                    return r.get("object") or r.get("obj")
        except Exception:
            pass
        return None

    def kg_termination_date(self, matter: str) -> str | None:
        """Return the termination / expiry date for this matter, if found."""
        if self._kg is None:
            return None
        try:
            rels = self._kg.query_relationship("terminates_on") or []
            for r in rels:
                if r.get("subject") == matter:
                    return r.get("object") or r.get("obj")
        except Exception:
            pass
        return None

    def kg_defined_terms(self, matter: str | None = None) -> list[dict]:
        """Return all defined terms extracted (optionally filtered by matter)."""
        if self._kg is None:
            return []
        try:
            stats = self._kg.stats() or {}
            entities = stats.get("entities", [])
            terms = [e for e in entities if e.get("entity_type") == "defined_term"]
            return terms
        except Exception:
            return []

    def kg_matter_summary(self, matter: str) -> dict:
        """Return a structured summary of everything the KG knows about a matter."""
        return {
            "matter": matter,
            "parties": self.kg_parties(matter),
            "effective_date": self.kg_effective_date(matter),
            "termination_date": self.kg_termination_date(matter),
        }

    # ── Clear ──────────────────────────────────────────────────────────────────

    def clear_matter(self, matter: str) -> int:
        """Delete all chunks for a given matter. Returns count deleted."""
        wing = _sanitize_wing(matter)
        results = self._collection.get(where={"wing": {"$eq": wing}})
        ids = results.get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
        # Remove from index
        self._index["wings"].pop(wing, None)
        self._index["doc_count"] = max(0, self._index.get("doc_count", 0) - len(ids))
        self._save_index()
        return len(ids)

    def clear_all(self) -> int:
        """Delete everything from the palace. Returns count deleted."""
        count = self._collection.count()
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._index = {"wings": {}, "doc_count": 0}
        self._save_index()
        return count
