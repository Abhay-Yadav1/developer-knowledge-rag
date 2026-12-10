# Developer Knowledge & Codebase Assistant

A local retrieval-augmented generation (RAG) pipeline for searching software documentation and source code. It indexes repository text into Chroma, retrieves relevant chunks with file and line metadata, and optionally uses Groq to produce cited answers.

## Features

- **Local indexing:** persistent Chroma database with FastEmbed vectors.
- **Source-aware chunks:** file paths and inclusive line ranges retained for citations.
- **Flexible retrieval:** cosine filtering, lexical reranking, MMR, BM25 hybrid search, and RAG Fusion.
- **Grounded answers:** Groq generation with numbered evidence citations and explicit refusal behavior.
- **Corrective retrieval:** optional LangGraph workflow that rewrites a failed query and retries once or more.
- **Retrieval evaluation:** hit rate, MRR, precision, refusal accuracy, threshold sweep, and report comparison.

## Quick start

### 1. Create a virtual environment

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
# source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
python -m pip install groq langgraph
python -m pip install kafka-python
```

Groq and LangGraph are only needed for answer generation and corrective retrieval. `kafka-python` is only needed for the asynchronous Kafka ingestion worker and test producer. Indexing and retrieval testing do not require an API key.

FastEmbed downloads `BAAI/bge-small-en-v1.5` the first time it is used and caches it locally.

### 3. Set the Groq API key

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

Alternatively, set `GROQ_API_KEY` in your shell. Never commit `.env` or credentials.

### 4. Index a repository

```bash
python -m src.ingestion.indexer "path/to/repository" --db chroma_db
```

Windows example:

```powershell
python -m src.ingestion.indexer "C:\path\to\repository" --db chroma_db
```

Indexing rebuilds the selected database by default. This removes stale chunks for changed or deleted files.

### 5. Ask a question

```bash
python ask.py "How does authentication work?"
```

The answer uses `chroma_db` and the default `BAAI/bge-small-en-v1.5` embedding model. Verify any displayed source path and line range before relying on a citation.

### 6. Run the HTTP API (GitHub repository workflow)

The API supports ingesting a public GitHub, GitLab, or Bitbucket repository and then asking questions against its isolated collection. Start the service from the project root:

```bash
python -m uvicorn src.api.app:app --reload --port 8000
```

The default development API key is `dev-secret-key`. For anything beyond local development, set `INTERNAL_API_KEY` in the environment (or `.env`) and send it in the `X-API-Key` header. Swagger UI is available at `http://127.0.0.1:8000/docs`.

First ingest the repository. Use a short unique `repo_id` of your choice (for example `shop-api`); it is an identifier, **not** the GitHub URL or a local folder path. Put the public HTTPS repository URL in `repo_url`:

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-secret-key" \
  -d '{"repo_id":"shop-api","repo_url":"https://github.com/OWNER/REPOSITORY"}'
```

Then use the same `repo_id` when asking:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-secret-key" \
  -d '{"repo_id":"shop-api","question":"How does SQL validation work?","max_retries":1}'
```

Swagger UI can do the same: authorize with the API key, call `/ingest`, then call `/ask` with the matching `repo_id`. The `/ask` endpoint alone does not clone or index a repository; if that ID has not been ingested, it returns 404. The API's `/ingest` endpoint accepts public HTTPS Git URLs. To index a local desktop folder, use the CLI workflow above, then ask through `ask.py`; a local path is not accepted as the API's `repo_url`.

Each `repo_id` maps to a sanitized Chroma collection name, so use the same ID for re-ingestion and questions. Sanitization replaces unsupported characters and may cause two different IDs to map to the same collection; prefer simple unique IDs containing letters, digits, `_`, or `-`. Re-ingesting an ID replaces that collection's indexed content and clears its cached answers.

### 7. Queue repository ingestion with Kafka

The optional Kafka worker consumes JSON jobs from `repo.ingest.requested`, indexes each public HTTPS Git repository into a collection for its `repo_id`, clears that repository's cached answers, and publishes a `READY` or `FAILED` event to `repo.ingest.status`. It can run alongside the HTTP API; the Compose file starts Redis and Kafka, not the API or worker.

Start the local Redis and single-node Kafka services:

```bash
docker compose up -d
```

In a PowerShell session, configure Redis for shared answer-cache invalidation and start the worker:

```powershell
$env:REDIS_URL = "redis://localhost:6379/0"
python -m src.infra.kafka_worker
```

The defaults connect to Kafka at `localhost:9092`, consume `repo.ingest.requested` in group `rag-ingestion-workers`, and publish status to `repo.ingest.status`. Override these with `KAFKA_BOOTSTRAP_SERVERS`, `KAFKA_INGEST_REQUEST_TOPIC`, `KAFKA_INGEST_STATUS_TOPIC`, and `KAFKA_CONSUMER_GROUP` as needed. `REDIS_URL` should point to the same Redis instance used by the API so ingestion invalidates its cached answers; if Redis is unavailable or unset, each process falls back to its own in-memory cache.

In another terminal, send a sample job (replace the URL with a repository you can index):

```bash
python -m src.infra.kafka_test_producer --repo-id shop-api --repo-url https://github.com/OWNER/REPOSITORY
```

The producer prints the Kafka partition and offset for the submitted request. The worker prints the final status event; other consumers can read that JSON from `repo.ingest.status`. The worker disables automatic offset commits and commits after processing and publishing status. A crash after indexing but before the commit can cause the job to run again, so treat ingestion as at-least-once. Kafka/Redis are local development services in the supplied Compose file, not a production security or availability setup.

## Common workflows

### Search an existing index

Add `--query` to preview retrieval results while indexing, or use `--no-index` to search without rebuilding:

```bash
python -m src.ingestion.indexer "path/to/repository" --db chroma_db --no-index --query "password reset" --k 5
```

The `repo` argument is still required with `--no-index`.

### Inspect retrieval scores

```bash
python -m src.retrieval.retriever "How does authentication work?" --db chroma_db --k 5 --min-score 0.65
```

The default threshold is a starting point. Use this command to inspect real cosine scores for your repository, model, and questions.

### Enable retrieval strategies

```bash
# Diversify selected chunks
python ask.py "How does authentication work?" --mmr

# Combine vector search with BM25
python ask.py "How does authentication work?" --hybrid

# Combine strategies and rewrite/retry failed retrievals
python ask.py "Where is graph state defined?" --hybrid --mmr --agent --max-retries 2
```

`--agent` rewrites the query only after a retrieval attempt finds no chunks above the threshold. It refuses after the configured retry limit.

### Use the no-download demo embedder

```bash
python -m src.ingestion.indexer "path/to/repository" --db demo_db --demo-embedder --query "reset a user password"
```

The hashing embedder is lexical and not semantic. Every search against a demo index must use `--demo-embedder` with the same database:

```bash
python -m src.retrieval.retriever "password reset" --db demo_db --demo-embedder
```

## Python API

```python
from src.ingestion.embedder import FastEmbedEmbedder
from src.ingestion.indexer import index_repository
from src.ingestion.vector_store import VectorStore
from src.retrieval.retriever import Retriever, format_context

embedder = FastEmbedEmbedder()
store = VectorStore("chroma_db", embedding_model=embedder.name)
index_repository("path/to/repository", embedder, store)

result = Retriever(embedder, store).retrieve("How does authentication work?")
print(format_context(result) if result.found else "No relevant chunks found.")
```

Always use the same embedding model for indexing and searching.

## Evaluation

The question file is a JSON object with a non-empty `questions` array. Each question has:

```json
{
  "id": "auth-1",
  "question": "How does authentication work?",
  "expected_files": ["src/auth.py"],
  "category": "code"
}
```

Paths are relative to the indexed repository. An empty `expected_files` array marks an unanswerable question. See [the sample question set](evaluation/questions_intelligent_db_query_agent.json).

Run retrieval evaluation:

```bash
python -m src.evaluation.runner evaluation/questions_intelligent_db_query_agent.json --db chroma_db --k 5 --min-score 0.65 --output results.json
```

Optional strategies:

```bash
python -m src.evaluation.runner evaluation/questions_intelligent_db_query_agent.json --db chroma_db --k 5 --hybrid --mmr --output results/hybrid_mmr.json
python -m src.evaluation.runner evaluation/questions_intelligent_db_query_agent.json --db chroma_db --k 5 --multi-query --output results/multi_query.json
```

Multi-query evaluation requires `GROQ_API_KEY`.

The report includes hit rate at 1, 3, and k; MRR; precision at k; refusal accuracy; and a threshold sweep. Compare two saved reports with:

```bash
python -m src.evaluation.compare evaluation/results/baseline.json evaluation/results/path_header.json
```

Saved reports in [evaluation/results/](evaluation/results/) are calibration examples for a particular repository, index, and question set, not general performance guarantees.

## Tests

```bash
pytest
```

The suite uses temporary repositories and the hashing embedder, so it does not require FastEmbed downloads or Groq access.

## Project layout

```text
ask.py                       Question-answering CLI
src/
  ingestion/
    file_discovery.py        Discover eligible repository files
    loader.py                Safely read text files
    chunker.py               Create line-aware chunks
    embedder.py              FastEmbed and hashing embedders
    vector_store.py          Persistent Chroma storage
    indexer.py               Indexing CLI
    service.py               Local/Git URL ingestion helpers for the API
  api/
    app.py                   FastAPI /health, /ingest, and /ask endpoints
  retrieval/
    retriever.py             Dense, MMR, hybrid, and multi-query retrieval
    bm25.py                  In-memory sparse retrieval and RRF
    multi_query.py           Groq query expansion
    generator.py             Cited answer generation
  agent/
    rag_graph.py             LangGraph corrective retrieval workflow
  infra/
    cache.py                 Redis answer cache with in-memory fallback
    kafka_worker.py          Asynchronous repository ingestion consumer
    kafka_test_producer.py   CLI producer for ingestion requests
  evaluation/
    runner.py                Retrieval evaluation CLI
    metrics.py               Retrieval metrics
    compare.py               Compare saved reports
tests/                       Unit and integration tests
evaluation/                  Question sets and saved reports
docs/                        Architecture and implementation notes
```

## Design notes

- [Architecture](docs/module-1-architecture.md)
- [Chunking](docs/module-2-chunking.md)
- [RAG implementation reference](docs/Rag_implementation.md)
- [Learning and code change audit](docs/learning-audit.md)

### Ingestion and indexing

Supported text extensions are `.java`, `.py`, `.md`, `.txt`, `.yml`, and `.yaml`. Discovery skips common generated folders, symlinks, and secret-like filenames.

Load limits reject files over 1 MB, null-byte files, unreadable UTF-8 files, and unreadable symlinks. Chunks use a 1,000-character limit with a two-line overlap and prefer blank-line boundaries.

Filename filtering is not a complete secret scanner. Review repository contents and discovery rules before indexing.

### Current limitations

- Indexes are rebuilt rather than incrementally updated.
- The BM25 index is recreated in memory for hybrid retrieval.
- The default lexical tokenizer is intentionally lightweight.
- Retrieval quality depends on the embedding model, repository, chunking, and threshold.

## Running the Full Stack with Docker (Any Laptop)

This setup spins up all 6 services (**MySQL 8**, **Redis**, **Apache Kafka**, **AuthRagServer**, **FastAPI RAG Service**, and **Kafka Ingestion Worker**) with zero local Python/Java/Maven setup required.

### Prerequisites
* **Docker Desktop** installed and running (green "Engine running" status).
* Both repositories cloned locally:
  * `developer-knowledge-rag`
  * `AuthRagServer`

### 1. Pull Latest Changes (Both Repos)
```powershell
cd path\to\AuthRagServer
git pull

cd path\to\developer-knowledge-rag
git pull
```

### 2. Create `.env` in `developer-knowledge-rag`
Create a `.env` file in the root of `developer-knowledge-rag` (this file is gitignored and must exist on each machine):

```env
GROQ_API_KEY=gsk_your_actual_groq_api_key
INTERNAL_API_KEY=dev-secret-key
# Optional: set this if AuthRagServer is not in ../AuthRagServer (use forward slashes)
AUTH_SERVER_PATH=../AuthRagServer
```

### 3. Build and Start All Services
Run from inside `developer-knowledge-rag`:

```powershell
# First time on a machine (or after code/Dockerfile changes)
docker compose up -d --build

# Normal daily start (no rebuild needed)
docker compose up -d
```

### 4. Verify Services & Health Checks
Wait ~15–20 seconds after startup, then verify:

```powershell
# Check all 6 containers are Up
docker ps

# Verify Auth Server (Port 9000)
curl.exe http://localhost:9000/api/auth/health

# Verify FastAPI AI Service + Redis Cache (Port 8000)
curl.exe http://localhost:8000/health

# Verify MySQL schemas (auth_db & core_db on host port 3307)
docker exec -it rag-mysql mysql -u root -prootpassword -e "SHOW TABLES FROM auth_db; SHOW TABLES FROM core_db;"
```

### 5. Useful Management Commands
```powershell
# View logs for a specific service
docker logs -f rag-auth-server
docker logs -f rag-ai-api
docker logs -f rag-kafka-worker

# Stop all containers (keeps MySQL, Redis, ChromaDB, and FastEmbed volumes intact)
docker compose down

# Stop and wipe all database/cache volumes (fresh reset)
docker compose down -v
```

### Service Port Map
| Service | Host Port | Notes |
| :--- | :--- | :--- |
| **AuthRagServer** | `9000` | OAuth2 / OIDC Auth Server (`/oauth2/jwks`, `/api/auth/register`) |
| **FastAPI AI API** | `8000` | Multi-tenant RAG API (`/ask`, `/ingest`, Swagger at `/docs`) |
| **MySQL 8** | `3307` | Hosts isolated `auth_db` and `core_db` schemas (`root` / `rootpassword`) |
| **Redis 7** | `6379` | Distributed answer cache & rate limiting |
| **Apache Kafka** | `9092` | Async repo ingestion (`repo.ingest.requested` / `repo.ingest.status`) |