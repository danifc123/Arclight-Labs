"""Single source of truth for the embedding model used by both ingestion and query time.

Using the same wrapper on both sides matters: if ingestion and query embeddings came
from different models (or different preprocessing), similarity search would be
comparing vectors from two different spaces.
"""

from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer


@lru_cache
def get_embedding_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_texts(texts: list[str], model_name: str) -> list[list[float]]:
    model = get_embedding_model(model_name)
    return model.encode(texts, show_progress_bar=False).tolist()
