"""Apache Kafka Async Ingestion Worker.

Flow:
    1. Listen on topic `repo.ingest.requested` (sent by Spring Boot or test producer)
    2. Clone & index the Git repo into an isolated ChromaDB collection
    3. Invalidate stale answers for that `repo_id` in shared Redis cache
    4. Publish result (`READY` or `FAILED`) to topic `repo.ingest.status`
    5. Commit Kafka offset ONLY after processing finishes (prevents lost jobs on crash)

Run locally:
    python -m src.infra.kafka_worker
"""

import json
import os
from typing import Any, Callable

from dotenv import load_dotenv
from kafka import KafkaConsumer, KafkaProducer

from src.infra.cache import create_answer_cache
from src.ingestion.embedder import FastEmbedEmbedder
from src.ingestion.service import ingest_github_url, sanitize_collection_name
from src.ingestion.vector_store import VectorStore

load_dotenv(override=True)

# Topic names: ek incoming jobs ke liye, ek outgoing status updates ke liye
REQUEST_TOPIC = os.environ.get("KAFKA_INGEST_REQUEST_TOPIC", "repo.ingest.requested")
STATUS_TOPIC = os.environ.get("KAFKA_INGEST_STATUS_TOPIC", "repo.ingest.status")
CONSUMER_GROUP = os.environ.get("KAFKA_CONSUMER_GROUP", "rag-ingestion-workers")


def process_ingest_event(
    event: dict[str, Any],
    ingest_fn: Callable[[str, str], dict[str, int]],
    cache: Any,
    publish_status_fn: Callable[[str, dict[str, Any]], None],
) -> dict[str, Any]:
    """Pure business logic: ek Kafka ingestion event process karta hai.

    Is function ko Kafka network loop se alag rakha hai taaki pytest bina Docker/Kafka
    ke saare cases (success, clone failure, bad payload) test kar sake.
    """
    repo_id = str(event.get("repo_id", "")).strip()
    repo_url = str(event.get("repo_url", "")).strip()

    # Step 1: Payload validate karo (galat message par worker crash nahi hona chahiye)
    if not repo_id or not repo_url:
        status_event = {
            "repo_id": repo_id or "unknown",
            "status": "FAILED",
            "error": "Missing required fields: 'repo_id' and 'repo_url'",
        }
        publish_status_fn(status_event["repo_id"], status_event)
        return status_event

    collection_name = sanitize_collection_name(repo_id)

    try:
        # Step 2: Repo clone + chunk + embed karke Chroma collection mein daalo
        stats = ingest_fn(repo_url, collection_name)

        # Step 3: Shared Redis cache mein is repo ke purane answers delete karo
        # Isse FastAPI ko next request par fresh code se naya answer milega
        cache.invalidate_repo(repo_id)

        status_event = {
            "repo_id": repo_id,
            "collection_name": collection_name,
            "status": "READY",
            "files_indexed": stats["files_indexed"],
            "chunks_indexed": stats["chunks_indexed"],
        }
    except Exception as exc:
        # Step 4 (Error Path): Agar Git URL galat ho ya network fail ho,
        # toh FAILED status publish karo taaki Spring Boot UI par error dikha sake
        status_event = {
            "repo_id": repo_id,
            "collection_name": collection_name,
            "status": "FAILED",
            "error": str(exc),
        }

    # Step 5: Final status (`READY` ya `FAILED`) Kafka status topic par bhejo
    publish_status_fn(repo_id, status_event)
    return status_event


def run_worker(db_path: str = "chroma_db") -> None:
    """Starts the long-running Kafka Consumer + Producer loop."""
    bootstrap_servers = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")

    # Embedder aur Redis cache ek hi baar startup par load honge
    print("[Worker] Loading FastEmbedEmbedder and connecting to cache...")
    embedder = FastEmbedEmbedder()
    cache = create_answer_cache()

    # Kafka Producer: processing complete hone par `repo.ingest.status` par JSON bhejega
    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        # Key = repo_id (bytes), taaki ek hi repo ke events hamesha order mein rahein
        key_serializer=lambda k: k.encode("utf-8"),
        # Value = Python dict ko JSON bytes mein convert karke Kafka ko bhejo
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    # Kafka Consumer: `repo.ingest.requested` topic ko continuously sunta rahega
    consumer = KafkaConsumer(
        REQUEST_TOPIC,
        bootstrap_servers=bootstrap_servers,
        # Same group_id wale sabhi workers load share karte hain (1 message -> sirf 1 worker)
        group_id=CONSUMER_GROUP,
        # Agar naya consumer group hai, toh topic ke shuru se pending messages uthao
        auto_offset_reset="earliest",
        # IMPORTANT: Auto-commit OFF! Hum kaam khatam hone par khud commit() karenge
        enable_auto_commit=False,
        # Incoming JSON bytes ko wapas Python dict banao
        value_deserializer=lambda raw: json.loads(raw.decode("utf-8")),
    )

    def _real_ingest(repo_url: str, collection_name: str) -> dict[str, int]:
        store = VectorStore(db_path, embedding_model=embedder.name, collection_name=collection_name)
        return ingest_github_url(repo_url, store, embedder)

    def _publish_status(repo_id: str, payload: dict[str, Any]) -> None:
        future = producer.send(STATUS_TOPIC, key=repo_id, value=payload)
        # .get(timeout=10) confirm karta hai ki Kafka broker ne message safely save kar liya
        future.get(timeout=10)
        producer.flush()

    print(
        f"[Worker] Listening on topic '{REQUEST_TOPIC}' "
        f"(group='{CONSUMER_GROUP}', broker='{bootstrap_servers}')..."
    )

    try:
        # Ye infinite blocking loop hai: jaise hi naya message aayega, turant wake up hoga
        for message in consumer:
            print(
                f"\n[Worker] Received offset={message.offset} partition={message.partition} "
                f"payload={message.value}"
            )
            result = process_ingest_event(
                event=message.value,
                ingest_fn=_real_ingest,
                cache=cache,
                publish_status_fn=_publish_status,
            )
            print(f"[Worker] Published to '{STATUS_TOPIC}': {result}")

            # Manual Offset Commit: Ab Kafka ko confirm karo ki ye message safely process ho gaya
            consumer.commit()
    except KeyboardInterrupt:
        print("\n[Worker] Shutting down cleanly...")
    finally:
        consumer.close()
        producer.close()


if __name__ == "__main__":
    run_worker()