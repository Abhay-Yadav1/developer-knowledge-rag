"""Offline unit tests for Kafka ingestion event processing."""

from src.infra.cache import InMemoryAnswerCache
from src.infra.kafka_worker import process_ingest_event


def test_process_ingest_event_success_invalidates_cache_and_publishes_ready():
    cache = InMemoryAnswerCache()
    cache.set("repo_101", "old question", {"answer": "stale answer"})
    published = []

    def fake_ingest(repo_url, collection_name):
        assert repo_url == "https://github.com/example/shop-api"
        assert collection_name == "repo_101"
        return {"files_indexed": 12, "chunks_indexed": 45}

    def fake_publish(key, payload):
        published.append((key, payload))

    result = process_ingest_event(
        event={"repo_id": "repo_101", "repo_url": "https://github.com/example/shop-api"},
        ingest_fn=fake_ingest,
        cache=cache,
        publish_status_fn=fake_publish,
    )

    assert result["status"] == "READY"
    assert result["files_indexed"] == 12
    assert result["chunks_indexed"] == 45
    # Stale cache invalidate hona chahiye
    assert cache.get("repo_101", "old question") is None
    # Status event publish hona chahiye
    assert published == [("repo_101", result)]


def test_process_ingest_event_publishes_failed_on_ingestion_error():
    cache = InMemoryAnswerCache()
    published = []

    def failing_ingest(repo_url, collection_name):
        raise RuntimeError("Repository not found (404)")

    result = process_ingest_event(
        event={"repo_id": "repo_999", "repo_url": "https://github.com/example/missing"},
        ingest_fn=failing_ingest,
        cache=cache,
        publish_status_fn=lambda k, p: published.append((k, p)),    
    )

    assert result["status"] == "FAILED"
    assert "404" in result["error"]
    assert published[0][0] == "repo_999"


def test_process_ingest_event_handles_missing_fields_without_crashing():
    cache = InMemoryAnswerCache()
    published = []

    result = process_ingest_event(
        event={"repo_id": "repo_bad"},  # repo_url missing hai
        ingest_fn=lambda u, c: {"files_indexed": 0, "chunks_indexed": 0},
        cache=cache,
        publish_status_fn=lambda k, p: published.append((k, p)),
    )

    assert result["status"] == "FAILED"
    assert "Missing required fields" in result["error"]
    assert len(published) == 1