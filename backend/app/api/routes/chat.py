from functools import lru_cache

from fastapi import APIRouter
from pydantic import BaseModel

from app.config import get_settings
from app.retrieval.vector_store import PaperVectorStore

router = APIRouter()


class Source(BaseModel):
    text: str
    arxiv_id: str
    chunk_index: int
    distance: float


class ChatRequest(BaseModel):
    query: str
    top_k: int = 5


class ChatResponse(BaseModel):
    query: str
    sources: list[Source]
    # Answer synthesis (retrieved sources -> LLM -> cited answer) is the next
    # milestone; see app/generation. Until then this stays null rather than
    # faking a response.
    answer: str | None = None


@lru_cache
def _get_vector_store() -> PaperVectorStore:
    settings = get_settings()
    return PaperVectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        embedding_model_name=settings.embedding_model_name,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    store = _get_vector_store()
    hits = store.query(request.query, top_k=request.top_k)
    sources = [
        Source(
            text=hit["text"],
            arxiv_id=hit["metadata"]["arxiv_id"],
            chunk_index=hit["metadata"]["chunk_index"],
            distance=hit["distance"],
        )
        for hit in hits
    ]
    return ChatResponse(query=request.query, sources=sources)
