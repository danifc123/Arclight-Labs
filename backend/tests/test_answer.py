from app.generation.answer import generate_answer
from app.generation.llm_client import LLMError
from app.generation.prompt import NO_ANSWER_SENTINEL

HITS = [
    {"text": "Chunk overlap keeps context.", "metadata": {"arxiv_id": "2411.1v1", "chunk_index": 3}},
    {"text": "Reranking improves recall.", "metadata": {"arxiv_id": "2503.2v1", "chunk_index": 0}},
]


class FakeLLM:
    def __init__(self, reply: str = "", error: Exception | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self._reply = reply
        self._error = error

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if self._error:
            raise self._error
        return self._reply


def test_should_return_answer_with_cited_sources_when_reply_cites_them() -> None:
    llm = FakeLLM("Reranking helps [S2].")

    result = generate_answer("does reranking help?", HITS, llm)

    assert result.status == "answered"
    assert result.answer == "Reranking helps [S2]."
    assert [(c.label, c.arxiv_id, c.chunk_index, c.url) for c in result.citations] == [
        ("S2", "2503.2v1", 0, "https://arxiv.org/abs/2503.2v1")
    ]


def test_should_send_labelled_excerpts_and_question_when_calling_the_model() -> None:
    llm = FakeLLM("x [S1]")

    generate_answer("why overlap?", HITS, llm)

    _, user = llm.calls[0]
    assert "[S1] Chunk overlap keeps context." in user
    assert "[S2] Reranking improves recall." in user
    assert "why overlap?" in user


def test_should_not_call_the_model_when_there_are_no_hits() -> None:
    llm = FakeLLM("anything")

    result = generate_answer("q", [], llm)

    assert (result.status, result.answer, llm.calls) == ("no_grounded_answer", None, [])


def test_should_withhold_the_answer_when_it_has_no_valid_citation() -> None:
    result = generate_answer("q", HITS, FakeLLM("Trust me, it works [S8]."))

    assert (result.status, result.answer, result.citations) == ("no_grounded_answer", None, [])


def test_should_report_no_grounded_answer_when_model_returns_the_sentinel() -> None:
    result = generate_answer("q", HITS, FakeLLM(f"{NO_ANSWER_SENTINEL} [S1]"))

    assert (result.status, result.answer) == ("no_grounded_answer", None)


def test_should_report_model_unavailable_when_the_client_fails() -> None:
    result = generate_answer("q", HITS, FakeLLM(error=LLMError("down")))

    assert (result.status, result.answer, result.citations) == ("llm_unavailable", None, [])
