from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.config import get_settings
from app.generation.answer import AnswerStatus, Citation, generate_answer
from app.generation.llm_client import LLMClient, build_llm_client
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
    answer: str | None = None
    answer_status: AnswerStatus
    citations: list[Citation] = []


@lru_cache
def get_vector_store() -> PaperVectorStore:
    settings = get_settings()
    return PaperVectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        embedding_model_name=settings.embedding_model_name,
    )


def get_llm_client() -> LLMClient:
    return build_llm_client(get_settings())


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    store: Annotated[PaperVectorStore, Depends(get_vector_store)],
    llm: Annotated[LLMClient, Depends(get_llm_client)],
) -> ChatResponse:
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
    generated = generate_answer(request.query, hits, llm)
    return ChatResponse(
        query=request.query,
        sources=sources,
        answer=generated.answer,
        answer_status=generated.status,
        citations=generated.citations,
    )
