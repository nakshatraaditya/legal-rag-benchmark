"""
Ingest layer: parse PDF/DOCX files and chunk them for the palace.
"""
from .chunker import Chunk, chunk_document
from .docx_parser import extract_with_metadata as parse_docx
from .pdf_parser import extract_with_metadata as parse_pdf

__all__ = ["parse_pdf", "parse_docx", "chunk_document", "Chunk"]
