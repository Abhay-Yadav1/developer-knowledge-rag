"""Simulates Spring Boot by publishing a `repo.ingest.requested` event to Kafka.

Usage:
    python -m src.infra.kafka_test_producer --repo-id demo_repo --repo-url https://github.com/octocat/Hello-World
"""

import argparse
import json
import os

from dotenv import load_dotenv
from kafka import KafkaProducer

from src.infra.kafka_worker import REQUEST_TOPIC

load_dotenv(override=True)


def main():
    parser = argparse.ArgumentParser(description="Send a test repo ingestion event to Kafka.")
    parser.add_argument("--repo-id", required=True, help="Unique repository ID (e.g. demo_repo)")
    parser.add_argument("--repo-url", required=True, help="Public HTTPS Git repository URL")
    args = parser.parse_args()

    bootstrap_servers = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")

    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        key_serializer=lambda k: k.encode("utf-8"),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    event = {"repo_id": args.repo_id, "repo_url": args.repo_url}
    # Key = repo_id bhejne se Kafka same repo ke events same partition mein rakhta hai
    record_meta = producer.send(REQUEST_TOPIC, key=args.repo_id, value=event).get(timeout=10)
    producer.flush()
    producer.close()

    print(
        f"[Producer] Sent event to topic='{record_meta.topic}' "
        f"partition={record_meta.partition} offset={record_meta.offset}: {event}"
    )


if __name__ == "__main__":
    main()