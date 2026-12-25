"""Extract text from paper PDFs and split it into chunks.

Chunking is a deliberate evaluation axis for this project (see app/evaluation):
different strategies trade off context completeness against retrieval precision.
`fixed_size` is the baseline; additional strategies (e.g. per-section, semantic)
get added here as the evaluation harness grows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

_APPENDIX_HEADING = re.compile(r"^\s*(appendix|appendices|apêndice)\b", re.IGNORECASE)
_NUMBERED_ENTRY = re.compile(r"^\s*\[(\d{1,3})\]\s+\S")
_REFERENCES_HEADING = re.compile(
    r"^\s*(?:(?:\d+|[IVX]+)\.?\s+)?(?:REFERENCES|References|BIBLIOGRAPHY|Bibliography|Referências)\s*$"
)
_MAX_LINES_PER_ENTRY = 8


@dataclass
class Chunk:
    arxiv_id: str
    chunk_index: int
    text: str


def extract_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def strip_references(text: str) -> str:
    """Return `text` without its reference list, keeping any appendix that follows it.

    Reference lists are dense with keywords and match queries without answering them.
    """
    lines = text.split("\n")
    headings = [i for i, line in enumerate(lines) if _REFERENCES_HEADING.match(line)]
    if not headings:
        return text

    heading = headings[-1]
    end = next(
        (i for i in range(heading + 1, len(lines)) if _APPENDIX_HEADING.match(lines[i])),
        len(lines),
    )
    start = _find_displaced_entries(lines, heading)
    return "\n".join(lines[:start] + lines[end:])


def _find_displaced_entries(lines: list[str], heading: int) -> int:
    """Return where the reference list starts, which may be above its heading.

    In two-column PDFs the last entries can be extracted before the heading. Only a
    run of at least two consecutively numbered entries counts, so that a body line
    starting with a citation is kept.
    """
    starts: list[int] = []
    expected: int | None = None
    last_start = heading
    for i in range(heading - 1, -1, -1):
        if last_start - i > _MAX_LINES_PER_ENTRY:
            break
        entry = _NUMBERED_ENTRY.match(lines[i])
        if entry and expected in (None, int(entry.group(1))):
            expected = int(entry.group(1)) - 1
            last_start = i
            starts.append(i)
    return starts[-1] if len(starts) > 1 else heading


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
    text = strip_references(extract_text(str(pdf_path)))
    return fixed_size_chunks(arxiv_id, text, chunk_size, chunk_overlap)
