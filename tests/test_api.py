"""Offline tests for multi-tenant FastAPI microservice (zero Groq/Chroma/Git calls)."""

from types import SimpleNamespace
from fastapi.testclient import TestClient

from src.agent.rag_graph import build_rag_graph
from src.api.app import create_app
from src.ingestion.service import sanitize_collection_name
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

    def fake_ingest(repo_url, collection_name):
        return {"files_indexed": 7, "chunks_indexed": 24}

    app = create_app(graph=graph, ingest_fn=fake_ingest, api_key="test-key")
    return TestClient(app)


def test_sanitize_collection_name_handles_tenant_ids():
    assert sanitize_collection_name("default") == "code_chunks"
    assert sanitize_collection_name("42") == "repo_42"
    assert sanitize_collection_name("rahul/shop-api") == "rahul_shop-api"


def test_health_and_api_key_security():
    with _make_test_client() as client:
        assert client.get("/health").status_code == 200
        res = client.post("/ask", json={"question": "How does validation work?"}, headers={"X-API-Key": "wrong"})
        assert res.status_code == 401


def test_ingest_indexes_repo_and_invalidates_stale_cache():
    with _make_test_client() as client:
        headers = {"X-API-Key": "test-key"}
        ask_payload = {"repo_id": "repo_101", "question": "How does validation work?"}

        # 1. Ask -> fresh (cached=False)
        res1 = client.post("/ask", json=ask_payload, headers=headers)
        assert res1.status_code == 200
        assert res1.json()["cached"] is False

        # 2. Repeat ask -> cached=True
        res2 = client.post("/ask", json=ask_payload, headers=headers)
        assert res2.json()["cached"] is True

        # 3. Re-ingest same repo -> cache invalidate hona chahiye
        ing = client.post(
            "/ingest",
            json={"repo_id": "repo_101", "repo_url": "https://github.com/example/shop-api"},
            headers=headers,
        )
        assert ing.status_code == 200
        assert ing.json()["collection_name"] == "repo_101"
        assert ing.json()["files_indexed"] == 7

        # 4. Ask after re-ingest -> fresh answer again (cached=False)
        res3 = client.post("/ask", json=ask_payload, headers=headers)
        assert res3.json()["cached"] is False