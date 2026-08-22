"""End-to-end ingestion: fetch papers from arXiv, chunk them, embed, and store in Chroma.

Usage:
    python scripts/ingest.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

from app.config import get_settings
from app.ingestion.chunking import chunk_paper
from app.ingestion.fetch_arxiv import fetch_papers
from app.retrieval.vector_store import PaperVectorStore


def main() -> None:
    settings = get_settings()
    raw_dir = Path("data/raw")

    print(f"Fetching papers for query: {settings.arxiv_query!r}")
    papers = fetch_papers(settings.arxiv_query, settings.arxiv_max_results, raw_dir)
    print(f"Fetched {len(papers)} new paper(s) (already-downloaded papers are skipped).")

    store = PaperVectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        embedding_model_name=settings.embedding_model_name,
    )

    for paper in tqdm(papers, desc="Chunking + embedding"):
        chunks = chunk_paper(
            Path(paper.pdf_path),
            paper.arxiv_id,
            settings.chunk_size,
            settings.chunk_overlap,
        )
        store.add_chunks(chunks)

    print(f"Vector store now holds {store.count()} chunks.")


if __name__ == "__main__":
    main()
