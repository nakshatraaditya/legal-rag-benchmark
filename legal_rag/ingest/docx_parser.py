"""
DOCX parser using python-docx.
Extracts paragraphs and tables, preserving heading structure for chunking.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

try:
    from docx import Document
    from docx.oxml.ns import qn
except ImportError as e:
    raise ImportError("python-docx required: pip install python-docx") from e


@dataclass
class DocxBlock:
    """A block of content from a DOCX file."""
    text: str
    style: str          # e.g. "Heading 1", "Normal", "Table"
    source: str


def _table_to_text(table) -> str:
    rows = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        rows.append(" | ".join(cells))
    return "\n".join(rows)


def extract_blocks(docx_path: str | Path) -> Iterator[DocxBlock]:
    """Yield content blocks, preserving heading hierarchy and tables."""
    path = Path(docx_path)
    doc = Document(str(path))
    body = doc.element.body

    for child in body:
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag

        if tag == "p":
            # Paragraph
            para_style = "Normal"
            try:
                style_elem = child.find(f".//{qn('w:pStyle')}")
                if style_elem is not None:
                    para_style = style_elem.get(qn("w:val"), "Normal")
            except Exception:
                pass

            text_parts = []
            for r in child.iter(qn("w:t")):
                if r.text:
                    text_parts.append(r.text)
            text = "".join(text_parts).strip()
            if text:
                yield DocxBlock(text=text, style=para_style, source=str(path))

        elif tag == "tbl":
            # Table — convert to pipe-delimited text
            rows = []
            for tr in child.iter(qn("w:tr")):
                cells = []
                for tc in tr.iter(qn("w:tc")):
                    cell_text_parts = []
                    for r in tc.iter(qn("w:t")):
                        if r.text:
                            cell_text_parts.append(r.text)
                    cells.append("".join(cell_text_parts).strip())
                rows.append(" | ".join(cells))
            table_text = "\n".join(rows)
            if table_text.strip():
                yield DocxBlock(text=table_text, style="Table", source=str(path))


def extract_full_text(docx_path: str | Path) -> str:
    blocks = list(extract_blocks(docx_path))
    return "\n\n".join(b.text for b in blocks)


def extract_with_metadata(docx_path: str | Path) -> dict:
    path = Path(docx_path)
    blocks = list(extract_blocks(path))
    headings = [b.text for b in blocks if "Heading" in b.style or "heading" in b.style.lower()]
    return {
        "source": str(path),
        "filename": path.name,
        "block_count": len(blocks),
        "headings": headings,
        "blocks": [{"style": b.style, "text": b.text} for b in blocks],
        "full_text": "\n\n".join(b.text for b in blocks),
    }
