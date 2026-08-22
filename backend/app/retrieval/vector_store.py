"""Thin wrapper around a local, persistent ChromaDB collection.

Chroma was chosen over Qdrant for this stage because it needs no separate service
(no Docker) to get started, which matters while the pipeline is still taking shape.
The store is accessed only through this module, so swapping to Qdrant later is a
localized change rather than a rewrite.
"""

from __future__ import annotations

import chromadb

from app.ingestion.chunking import Chunk
from app.ingestion.embed import embed_texts


class PaperVectorStore:
    def __init__(self, persist_dir: str, collection_name: str, embedding_model_name: str):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(collection_name)
        self._embedding_model_name = embedding_model_name

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        texts = [c.text for c in chunks]
        embeddings = embed_texts(texts, self._embedding_model_name)
        self._collection.add(
            ids=[f"{c.arxiv_id}::{c.chunk_index}" for c in chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=[{"arxiv_id": c.arxiv_id, "chunk_index": c.chunk_index} for c in chunks],
        )

    def query(self, query_text: str, top_k: int = 5) -> list[dict]:
        [query_embedding] = embed_texts([query_text], self._embedding_model_name)
        results = self._collection.query(query_embeddings=[query_embedding], n_results=top_k)

        hits = []
        for text, metadata, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            hits.append({"text": text, "metadata": metadata, "distance": distance})
        return hits

    def count(self) -> int:
        return self._collection.count()
