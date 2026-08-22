"""Fetch paper metadata and PDFs from arXiv for ingestion into Compass."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import arxiv
import httpx


@dataclass
class PaperRecord:
    arxiv_id: str
    title: str
    authors: list[str]
    summary: str
    published: str
    pdf_path: str


def fetch_papers(query: str, max_results: int, raw_dir: Path) -> list[PaperRecord]:
    """Search arXiv, download each paper's PDF into `raw_dir`, and return metadata.

    Papers already downloaded (same arxiv_id) are skipped so re-running ingestion
    doesn't re-fetch everything.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = raw_dir / "metadata.jsonl"

    already_fetched = _load_existing_ids(metadata_path)

    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    records: list[PaperRecord] = []
    with metadata_path.open("a", encoding="utf-8") as metadata_file:
        for result in client.results(search):
            arxiv_id = result.get_short_id()
            if arxiv_id in already_fetched:
                continue

            pdf_filename = f"{arxiv_id.replace('/', '_')}.pdf"
            pdf_path = raw_dir / pdf_filename
            _download_pdf(result.pdf_url, pdf_path)

            record = PaperRecord(
                arxiv_id=arxiv_id,
                title=result.title.strip(),
                authors=[author.name for author in result.authors],
                summary=result.summary.strip(),
                published=result.published.isoformat(),
                pdf_path=str(pdf_path),
            )
            records.append(record)
            metadata_file.write(json.dumps(asdict(record)) + "\n")

    return records


def _download_pdf(pdf_url: str, dest: Path) -> None:
    with httpx.stream("GET", pdf_url, follow_redirects=True, timeout=30.0) as response:
        response.raise_for_status()
        with dest.open("wb") as f:
            for chunk in response.iter_bytes():
                f.write(chunk)


def _load_existing_ids(metadata_path: Path) -> set[str]:
    if not metadata_path.exists():
        return set()
    ids = set()
    with metadata_path.open(encoding="utf-8") as f:
        for line in f:
            ids.add(json.loads(line)["arxiv_id"])
    return ids
