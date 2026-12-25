"""Orchestrate retrieved chunks -> prompt -> model -> validated citations."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

from app.generation.citations import extract_citations
from app.generation.llm_client import LLMClient, LLMError
from app.generation.prompt import NO_ANSWER_SENTINEL, SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)

AnswerStatus = Literal["answered", "no_grounded_answer", "llm_unavailable"]


@dataclass
class Citation:
    label: str
    arxiv_id: str
    chunk_index: int
    url: str


@dataclass
class GeneratedAnswer:
    status: AnswerStatus
    answer: str | None = None
    citations: list[Citation] = field(default_factory=list)


def generate_answer(question: str, hits: list[dict], llm: LLMClient) -> GeneratedAnswer:
    """Return an answer only when it cites at least one of the retrieved chunks."""
    if not hits:
        return GeneratedAnswer("no_grounded_answer")

    try:
        reply = llm.complete(SYSTEM_PROMPT, build_user_prompt(question, hits))
    except LLMError as error:
        logger.warning("Answer generation failed: %s", error)
        return GeneratedAnswer("llm_unavailable")

    text, numbers = extract_citations(reply.strip(), len(hits))
    if not numbers or NO_ANSWER_SENTINEL in text:
        return GeneratedAnswer("no_grounded_answer")
    return GeneratedAnswer("answered", text, [_citation(n, hits[n - 1]) for n in numbers])


def _citation(number: int, hit: dict) -> Citation:
    arxiv_id = hit["metadata"]["arxiv_id"]
    return Citation(
        label=f"S{number}",
        arxiv_id=arxiv_id,
        chunk_index=hit["metadata"]["chunk_index"],
        url=f"https://arxiv.org/abs/{arxiv_id}",
    )
