"""Extract text from paper PDFs and split it into chunks.

Chunking is a deliberate evaluation axis for this project (see app/evaluation):
different strategies trade off context completeness against retrieval precision.
`fixed_size` is the baseline; additional strategies (e.g. per-section, semantic)
get added here as the evaluation harness grows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


@dataclass
class Chunk:
    arxiv_id: str
    chunk_index: int
    text: str


def extract_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def fixed_size_chunks(
    arxiv_id: str, text: str, chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [
        Chunk(arxiv_id=arxiv_id, chunk_index=i, text=piece)
        for i, piece in enumerate(splitter.split_text(text))
    ]


def chunk_paper(pdf_path: Path, arxiv_id: str, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    text = extract_text(str(pdf_path))
    return fixed_size_chunks(arxiv_id, text, chunk_size, chunk_overlap)
