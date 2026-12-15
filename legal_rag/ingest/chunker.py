"""
Legal-aware text chunker.

Strategy:
  1. Split on legal section/clause headers first (e.g. "Section 3.", "ARTICLE IV", "3.1")
  2. Within each section, split by paragraphs if the section is too large
  3. Apply overlap so context is not lost at boundaries

Each chunk carries source metadata (file, section title, chunk index).
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .tokens import approximate_tokens

# Matches section headers in both legal documents and books/reports.
_SECTION_RE = re.compile(
    r"(?:^|\n)"
    r"(?:"
    # Legal: SECTION 3, ARTICLE IV, CLAUSE 2, PART I, SCHEDULE A
    r"(?:SECTION|ARTICLE|CLAUSE|PART|SCHEDULE|EXHIBIT|ANNEX)\s+[\w\.\-]+"
    # Legal: 3.1 Definitions, 10. Termination
    r"|(?:\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{3,60})"
    # Legal recitals
    r"|(?:(?:WHEREAS|NOW,\s*THEREFORE|IN WITNESS WHEREOF)[,\s])"
    # Book front matter: Foreword, Preface, Introduction, Acknowledgments, etc.
    r"|(?:(?:Foreword|Preface|Introduction|Acknowledgments?|Dedication|Prologue|Epilogue"
    r"|About the Authors?|About This Book|Table of Contents|Index|Glossary"
    r"|Executive Summary|Abstract|Overview|Summary|Conclusion|References?|Bibliography"
    r"|Appendix\s*[\w\d]*)\s*$)"
    # Book chapters: "Chapter 1", "Chapter 1: Title", "CHAPTER ONE"
    r"|(?:Chapter\s+(?:\d+|[IVXLCDM]+|One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten"
    r"|Eleven|Twelve|Thirteen|Fourteen|Fifteen)[^\n]{0,80})"
    # PART I: Title (book parts)
    r"|(?:PART\s+(?:[IVXLCDM]+|\d+)[^\n]{0,60})"
    r")",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass
class Chunk:
    text: str
    source: str                  # file path
    filename: str
    section: str = ""            # nearest section header
    chunk_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "source": self.source,
            "filename": self.filename,
            "section": self.section,
            "chunk_index": self.chunk_index,
            **self.metadata,
        }


def _split_oversized(paragraph: str, max_tokens: int, count_tokens) -> list[str]:
    """Break a single paragraph that exceeds max_tokens on its own.

    Without this a 2,000-token clause becomes one chunk, and every token past
    the embedder's limit is dropped. Prefer sentence boundaries; fall back to a
    hard word split for unbroken text.
    """
    if count_tokens(paragraph) <= max_tokens:
        return [paragraph]

    pieces, current = [], []
    for sentence in re.split(r"(?<=[.;:])\s+", paragraph):
        candidate = " ".join(current + [sentence])
        if current and count_tokens(candidate) > max_tokens:
            pieces.append(" ".join(current))
            current = [sentence]
        else:
            current.append(sentence)
    if current:
        pieces.append(" ".join(current))

    out = []
    for piece in pieces:
        if count_tokens(piece) <= max_tokens:
            out.append(piece)
            continue
        words, buf = piece.split(), []
        for word in words:
            if buf and count_tokens(" ".join(buf + [word])) > max_tokens:
                out.append(" ".join(buf))
                buf = [word]
            else:
                buf.append(word)
        if buf:
            out.append(" ".join(buf))
    return out


def _split_by_paragraphs(text: str, max_tokens: int, overlap_tokens: int, count_tokens=None) -> list[str]:
    """Split text into chunks at paragraph boundaries."""
    count_tokens = count_tokens or approximate_tokens
    paragraphs = [
        piece
        for p in re.split(r"\n{2,}", text)
        if p.strip()
        for piece in _split_oversized(p.strip(), max_tokens, count_tokens)
    ]
    chunks: list[str] = []
    current_parts: list[str] = []
    current_tokens = 0

    for para in paragraphs:
        para_tokens = count_tokens(para)

        if current_tokens + para_tokens > max_tokens and current_parts:
            chunks.append("\n\n".join(current_parts))
            # keep tail as overlap
            overlap_parts: list[str] = []
            overlap_t = 0
            for p in reversed(current_parts):
                t = count_tokens(p)
                if overlap_t + t <= overlap_tokens:
                    overlap_parts.insert(0, p)
                    overlap_t += t
                else:
                    break
            current_parts = overlap_parts
            current_tokens = overlap_t

        current_parts.append(para)
        current_tokens += para_tokens

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    # Adding a paragraph after an overlap tail can overshoot the target, so
    # enforce the cap once more rather than trusting the accumulation.
    capped: list[str] = []
    for chunk in chunks:
        capped.extend(_split_oversized(chunk, max_tokens, count_tokens))
    return capped


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 220,
    chunk_overlap: int = 40,
    count_tokens: Callable[[str], int] | None = None,
) -> list[Chunk]:
    """
    Split text into legal-aware chunks.
    Sections are kept together where possible; oversized sections are split by paragraph.
    """
    count_tokens = count_tokens or approximate_tokens
    source_path = Path(source)
    filename = source_path.name

    # Find section boundaries
    matches = list(_SECTION_RE.finditer(text))
    if not matches:
        # No section structure found — split by paragraphs directly
        raw_chunks = _split_by_paragraphs(text, chunk_size, chunk_overlap, count_tokens)
        return [
            Chunk(
                text=c,
                source=source,
                filename=filename,
                section="",
                chunk_index=i,
            )
            for i, c in enumerate(raw_chunks)
        ]

    # Split into sections
    sections: list[tuple[str, str]] = []  # (header, body)
    for idx, match in enumerate(matches):
        header = match.group().strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append((header, body))

    # Prepend any text before the first section as a preamble
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.insert(0, ("PREAMBLE", preamble))

    chunks: list[Chunk] = []
    chunk_idx = 0

    for header, body in sections:
        section_text = f"{header}\n{body}" if header != "PREAMBLE" else body
        if count_tokens(section_text) <= chunk_size:
            chunks.append(
                Chunk(
                    text=section_text,
                    source=source,
                    filename=filename,
                    section=header,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1
        else:
            # Section too large — split by paragraph, prefix each with header
            # Reserve room for the header that gets prefixed to every sub-chunk.
            budget = max(32, chunk_size - count_tokens(header) - 1)
            sub_chunks = _split_by_paragraphs(body, budget, chunk_overlap, count_tokens)
            for sub in sub_chunks:
                chunks.append(
                    Chunk(
                        text=f"{header}\n{sub}",
                        source=source,
                        filename=filename,
                        section=header,
                        chunk_index=chunk_idx,
                    )
                )
                chunk_idx += 1

    return chunks


_TABLE_MARKER_RE = re.compile(r"\[TABLE\](.*?)\[/TABLE\]", re.DOTALL)


def _tag_table_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """
    Post-process chunks: if a chunk contains [TABLE]...[/TABLE] content,
    strip the markers, clean the text, and mark metadata is_table=True.
    """
    result = []
    for chunk in chunks:
        if "[TABLE]" in chunk.text:
            # Extract table content, strip markers
            clean = _TABLE_MARKER_RE.sub(
                lambda m: f"[Table data]\n{m.group(1).strip()}", chunk.text
            )
            chunk.text = clean.strip()
            chunk.metadata["is_table"] = "true"
        else:
            chunk.metadata["is_table"] = "false"
        result.append(chunk)
    return result


def chunk_document(
    doc: dict,
    chunk_size: int = 220,
    chunk_overlap: int = 40,
    count_tokens: Callable[[str], int] | None = None,
) -> list[Chunk]:
    """
    Chunk a parsed document dict (output of pdf_parser or docx_parser).
    Attaches page/block metadata where available.
    """
    source = doc["source"]
    chunks = chunk_text(
        doc["full_text"],
        source=source,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        count_tokens=count_tokens,
    )
    # attach extra metadata
    for c in chunks:
        c.metadata["filename"] = doc.get("filename", Path(source).name)
        if "page_count" in doc:
            c.metadata["page_count"] = doc["page_count"]
    # Tag table chunks
    chunks = _tag_table_chunks(chunks)
    return chunks
