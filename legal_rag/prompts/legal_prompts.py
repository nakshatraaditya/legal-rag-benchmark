"""Prompt templates for the legal RAG pipeline."""
from __future__ import annotations


def _deduplicate_chunks(chunks: list[dict]) -> list[dict]:
    """Drop chunks whose opening text repeats one already included."""
    seen: set[str] = set()
    unique = []
    for chunk in chunks:
        fingerprint = chunk.get("text", "")[:120].strip()
        if fingerprint not in seen:
            seen.add(fingerprint)
            unique.append(chunk)
    return unique


def _build_context(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(_deduplicate_chunks(chunks), 1):
        meta = chunk.get("metadata", {})
        header = f"[Source {i}: {meta.get('filename', 'unknown')}"
        if meta.get("section"):
            header += f" — {meta['section']}"
        if meta.get("is_table", "false") == "true":
            header += " — TABLE DATA"
        parts.append(f"{header}]\n{chunk['text']}")
    return "\n\n---\n\n".join(parts)


def _build_kg_block(kg_summary: dict | None) -> str:
    """Format knowledge-graph facts as a structured block, or "" if there are none."""
    if not kg_summary:
        return ""

    lines = []
    if kg_summary.get("parties"):
        lines.append(f"Parties: {', '.join(dict.fromkeys(kg_summary['parties']))}")
    if kg_summary.get("effective_date"):
        lines.append(f"Effective date: {kg_summary['effective_date']}")
    if kg_summary.get("termination_date"):
        lines.append(f"Termination date: {kg_summary['termination_date']}")

    for key in ("liability_cap", "fee", "salary", "rent", "deposit"):
        value = kg_summary.get(key)
        if not value:
            continue
        rendered = ", ".join(dict.fromkeys(value)) if isinstance(value, list) else str(value)
        lines.append(f"{key.replace('_', ' ').title()}: {rendered}")

    if not lines:
        return ""
    return "STRUCTURED FACTS (extracted entities):\n" + "\n".join(lines) + "\n\n"


def build_rag_prompt(
    query: str,
    context_chunks: list[dict],
    matter: str = "",
    kg_summary: dict | None = None,
) -> str:
    """Build the RAG prompt, optionally prepending knowledge-graph facts."""
    matter_line = f"Client matter: {matter}\n" if matter else ""

    return f"""You are a legal document assistant. Answer the question using only the excerpts below.

{matter_line}{_build_kg_block(kg_summary)}DOCUMENT EXCERPTS:
{_build_context(context_chunks)}

---

QUESTION: {query}

INSTRUCTIONS:
- Answer only from the excerpts above. Never supply legal knowledge they do not contain.
- If the question names a specific module, schedule, section, party, or defined term, \
check that the excerpts actually cover that exact one. If they only cover a different \
one, reply that the documents do not address the item asked about, and say which ones \
they do cover. Never substitute a similar provision from elsewhere in the agreement.
- If the excerpts do not answer the question, say so plainly instead of inferring.
- Cite the source for each key point, e.g. "Per [Source 1]...", quoting the operative \
wording where the exact figure or deadline matters.
- Where several excerpts cover one point, synthesise them into a single statement.
- Sources marked "TABLE DATA" hold figures and lists; use them only where they answer \
the question directly.
- If STRUCTURED FACTS appear above, treat them as authoritative for party names and dates.
- Write in clear prose. Use bullets only for genuinely distinct items.

ANSWER:"""


# Retained for callers that imported the KG-specific name.
build_rag_prompt_with_kg = build_rag_prompt


def build_summary_prompt(text: str, doc_name: str = "") -> str:
    """Build a prompt to summarise a legal document."""
    name_line = f"Document: {doc_name}\n" if doc_name else ""
    return f"""You are a legal document summarizer. Summarize the key provisions of the \
following document clearly and concisely.

{name_line}DOCUMENT TEXT:
{text[:6000]}

INSTRUCTIONS:
- Identify the type of document (e.g. NDA, service agreement, employment contract).
- List the key parties.
- Summarize the main obligations, rights, and restrictions.
- Note any unusual or high-risk clauses.
- Keep the summary factual — do not add legal advice.

SUMMARY:"""


def build_clause_extraction_prompt(text: str, clause_type: str) -> str:
    """Build a prompt to extract a specific clause type from a document."""
    return f"""Extract all "{clause_type}" clauses from the following legal text. \
Return each clause verbatim with its section number.

TEXT:
{text[:6000]}

Return only the clauses found. If none are found, say "No {clause_type} clauses found."

CLAUSES:"""
