"""Offline tests for FastAPI microservice (zero Groq/ChromaDB calls)."""

from types import SimpleNamespace
from fastapi.testclient import TestClient

from src.agent.rag_graph import build_rag_graph
from src.api.app import create_app
from src.ingestion.vector_store import SearchResult


def _make_test_client():
    class FakeRetriever:
        def retrieve(self, query):
            return SimpleNamespace(
                chunks=[SearchResult("id1", "agents/query_validator.py", 1, 20, "py", "def validate(): pass", 0.88)]
            )

    graph = build_rag_graph(
        FakeRetriever(),
        rewriter_fn=lambda q, prev: prev,
        generator_fn=lambda q, ctx: "QueryValidator checks SQL keywords [1].",
    )
    app = create_app(graph=graph, api_key="test-key")
    return TestClient(app)


def test_health_endpoint():
    with _make_test_client() as client:
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"


def test_ask_rejects_wrong_api_key():
    with _make_test_client() as client:
        res = client.post("/ask", json={"question": "How does validation work?"}, headers={"X-API-Key": "wrong"})
        assert res.status_code == 401


def test_ask_returns_answer_and_hits_cache_on_repeat():
    with _make_test_client() as client:
        headers = {"X-API-Key": "test-key"}
        payload = {"question": "How does validation work?"}

        # 1st call: fresh answer
        res1 = client.post("/ask", json=payload, headers=headers)
        assert res1.status_code == 200
        body1 = res1.json()
        assert body1["status"] == "answered"
        assert body1["cached"] is False
        assert body1["sources"][0]["file_path"] == "agents/query_validator.py"

        # 2nd call: same question -> cache hit!
        res2 = client.post("/ask", json=payload, headers=headers)
        assert res2.status_code == 200
        assert res2.json()["cached"] is True