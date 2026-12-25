from fastapi.testclient import TestClient

from app.api.routes.chat import get_llm_client, get_vector_store
from app.main import app


class FakeStore:
    def query(self, query_text: str, top_k: int = 5) -> list[dict]:
        return [
            {
                "text": "Reranking improves recall.",
                "metadata": {"arxiv_id": "2503.2v1", "chunk_index": 0},
                "distance": 0.2,
            }
        ]


class FakeLLM:
    def complete(self, system: str, user: str) -> str:
        return "Yes [S1]."


def test_should_return_answer_citations_and_sources_when_asking_a_question() -> None:
    app.dependency_overrides[get_vector_store] = FakeStore
    app.dependency_overrides[get_llm_client] = FakeLLM

    response = TestClient(app).post("/chat", json={"query": "does reranking help?"})

    app.dependency_overrides.clear()
    body = response.json()
    assert response.status_code == 200
    assert body["answer"] == "Yes [S1]."
    assert body["answer_status"] == "answered"
    assert body["citations"][0]["url"] == "https://arxiv.org/abs/2503.2v1"
    assert body["sources"][0]["distance"] == 0.2
