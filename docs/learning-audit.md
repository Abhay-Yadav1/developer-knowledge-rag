# Learning and Code Change Audit

Use this file as a running set of revision notes while building the project. Each entry explains what changed, why it changed, how the code works, and what to remember when evaluating it. Append each new entry after the previous one so the audit remains in chronological order.

## Entry template

Copy this section for each meaningful code change:

```markdown
## YYYY-MM-DD — Short change title

### What changed
- Files and behavior changed.

### Why
- The problem or learning goal behind the change.

### How it works
- The key implementation idea, in your own words.

### What I learned
- Concepts, trade-offs, or debugging lessons to remember.

### Limitations and next steps
- What this change does not solve and what to explore next.

### Verification
- Commands or manual checks run, and the outcome. Write “Not run” if nothing was checked.
```

Keep entries focused on behavior and reasoning rather than copying a full diff. Mention important functions or files so you can find the implementation later. Record only checks that were actually run.

## 2026-11-02 — Retrieval quality: lightweight lexical reranking

### What changed

- `src/retrieval/retriever.py` requests a wider candidate pool from the vector store (four times the requested `k`).
- It refines candidate order using exact query terms, code identifiers such as `MAX_RETRIES`, and matching terms in file paths.
- It still returns at most `k` chunks.
- The original cosine similarity score is unchanged, and `min_score` is still applied to that score.

### Why

Embeddings are useful for matching meaning, but can rank exact function names, configuration keys, or error identifiers poorly. A wider candidate pool plus a small lexical ranking signal can improve those exact matches without adding a model or runtime dependency.

### How it works

The query and chunk text are tokenized into lowercase words, with underscore-separated identifiers kept together. Candidates receive a small ranking bonus based on query-token coverage, with a smaller bonus for matching terms in the source path. The cosine score remains the relevance threshold score.

### What I learned

- Dense vector search and lexical matching provide different signals: semantic similarity helps with paraphrases, while exact token matches help with identifiers.
- Reranking only changes the order of retrieved candidates; it cannot find a relevant chunk that was absent from the candidate pool.
- A ranking bonus and the original similarity score serve different purposes. Here, ranking can change without changing threshold eligibility.

### Limitations and next steps

This is not full hybrid search. It only reorders candidates found by vector search. A next experiment is to add a separate keyword retriever such as BM25, combine its results with vector results, and compare both approaches using the same evaluation questions and index.

### Verification

Tests were not run after this change. To evaluate it, keep the repository index, question set, and evaluation settings the same, then compare hit rate, MRR, precision@k, and per-question results.

## 2026-11-23 - Retrieval diversity: Maximal Marginal Relevance (MMR)

### What changed

- `src/retrieval/retriever.py` adds an optional MMR selection path, disabled by default through `use_mmr=False`.
- When enabled, retrieval gathers a candidate pool of `4 × k`, applies the existing lexical reranker, then selects up to `k` chunks using query relevance and redundancy against already selected chunks.
- `src/ingestion/vector_store.py` can include each result's stored embedding on request. The retriever asks for vectors only when MMR is enabled; ordinary retrieval avoids the extra vector payload.
- `src/evaluation/runner.py` adds `--mmr` and `--mmr-lambda` so MMR can be evaluated and its relevance/diversity balance adjusted.
- `tests/test_retriever.py` covers reducing duplicate results and rejecting lambda values outside 0 to 1.

### Why

Top-k vector search can return several nearly identical chunks, using result slots that could provide evidence from other relevant parts of the repository. MMR tries to keep results relevant while reducing redundancy.

### How it works

`_mmr_select` keeps the first candidate as the initial result. For each later slot, it chooses the remaining candidate with the highest score:

`lambda × query_similarity - (1 - lambda) × max_similarity_to_selected`

Query similarity is the candidate's cosine score, and redundancy is the highest cosine similarity between that candidate's embedding and any selected chunk. The default lambda is `0.7`, weighting query relevance more heavily than diversity. A lambda of `1` removes the redundancy penalty; a lambda of `0` gives the penalty full weight after the first result. MMR selection happens before the existing `min_score` filter, which continues to use the original query cosine score.

### What I learned

- MMR adds diversity by considering relationships between results, not just each result's similarity to the query.
- It needs candidate embeddings to measure redundancy, so retrieving vectors can be conditional on MMR being enabled.
- The first result is fixed to the top candidate after lexical reranking. Later choices use cosine query scores and embedding similarity in the MMR formula.
- A wider candidate pool gives MMR more choices, but it cannot select relevant chunks that vector search did not retrieve.

### Limitations and next steps

MMR diversifies the vector-search candidate pool; it does not add a separate sparse keyword retriever. Compare MMR on and off using the same index, question set, `k`, and threshold. Try multiple lambda values and inspect aggregate metrics and per-question results. Sparse retrieval such as BM25 remains a possible next technique.

### Verification

MMR-focused tests are present in `tests/test_retriever.py`, but no test or evaluation run was performed while recording this entry.

## 2026-11-26 — Sparse retrieval with BM25 and rank fusion

### What changed

- `src/retrieval/bm25.py` adds a small in-memory BM25 index over indexed chunks, tokenizing both chunk text and file paths so exact identifiers and filenames can match.
- `src/ingestion/vector_store.py` exposes stored chunks to build that index. `Retriever(use_hybrid=True)` runs BM25 alongside dense vector retrieval and merges ranked lists with reciprocal rank fusion (RRF).
- `src/evaluation/runner.py` exposes the option as `--hybrid`; focused tests cover lexical ranking, fusion, relevance, and threshold behavior.

### Why

Vector similarity can miss rare exact terms such as function names, configuration keys, and filenames. BM25 supplies a separate lexical signal, while rank fusion combines orderings without needing to normalize cosine similarity and BM25 scores onto the same numeric scale.

### How it works

BM25 uses term frequency, inverse document frequency, and document-length normalization (`k1=1.5`, `b=0.75`). The index is built from all stored chunks when a hybrid retriever is constructed. RRF adds `1 / (60 + rank)` for each chunk's position in each ranked list and deduplicates by chunk ID. The original cosine score is preserved for the existing `min_score` filter; BM25 rank alone does not make a chunk pass that threshold.

### What I learned

- Dense and sparse retrieval capture different evidence: semantic similarity helps with paraphrases, while BM25 can reward exact repository vocabulary.
- Rank fusion avoids comparing incomparable raw score scales, but depends on each input list's ordering and the chosen candidate pool.
- Adding BM25 has a cost: this implementation loads all chunks and builds an in-memory index at retriever startup, so index size affects memory and startup time.
- Evaluation is only meaningful as a controlled comparison when repository/index, questions, `k`, and threshold match. The saved `hybrid.json` and `baseline.json` use different thresholds (0.65 and 0.5), so their metric differences do not isolate the effect of hybrid retrieval.

### Limitations and next steps

The index is rebuilt in memory rather than persisted or incrementally updated, and the tokenizer is deliberately simple. Try the same evaluation settings with hybrid on and off, inspect per-question wins and losses, and consider lifecycle or scaling improvements if the corpus grows.

### Verification

BM25 unit and hybrid retrieval tests are present in `tests/test_bm25.py` and `tests/test_retriever.py`. The saved `evaluation/results/hybrid.json` reports 18 questions at `k=5`, threshold 0.65: hit rate@k 0.786, MRR 0.631, precision@k 0.314, and refusal accuracy 1.0. These are recorded artifact values; no tests or new evaluation were run while writing this entry.

## 2026-11-27 — Multi-query retrieval with RAG Fusion

### What changed

- `src/retrieval/multi_query.py` asks Groq for up to three alternate search phrasings, keeps the original question, strips simple list formatting, removes case-insensitive duplicates, and falls back to the original query on handled API errors.
- `src/retrieval/retriever.py` embeds and searches each query, then merges dense result lists with the same RRF helper. `src/evaluation/runner.py` exposes this via `--multi-query`.
- `tests/test_multi_query.py` uses an injected fake LLM function for offline parsing, deduplication, limits, and fallback checks; a retriever test checks fusion with a fake query generator.

### Why

A question may use different wording from the names and terms in source code. Searching several generated formulations can broaden dense retrieval while preserving the user's original wording as one of the searches.

### How it works

Each query gets its own vector search over a wider candidate pool. RRF combines the ranked lists by chunk ID, retaining the best available cosine score for the later threshold filter. Multi-query mode uses Groq by default, so it adds network latency, API use, and dependence on generated query quality. If the LLM call raises one of the handled API errors, retrieval continues with the original query.

### What I learned

- Query expansion changes the search inputs; fusion then combines rankings, allowing a chunk found by different phrasings to rise in the merged list.
- Keeping the original query protects against losing the user's intent, and deterministic injected generators make the core retrieval behavior testable without live API calls.
- More searches do not guarantee better results: generated variants can add noise, and RRF cannot recover evidence missing from every candidate list.
- The saved `multi_query.json` and `hybrid.json` use the same 18-question set, `k=5`, and threshold 0.65. The recorded multi-query report has hit rate@k 0.857 and MRR 0.750 versus hybrid's 0.786 and 0.631, while refusal accuracy is 0.25 versus 1.0. This is a comparison of those saved runs, not proof of a general improvement; inspect the per-question results and repeat on the same index/settings before drawing a broader conclusion.

### Limitations and next steps

Multi-query retrieval currently expands the dense search; hybrid mode separately adds BM25, and both can be enabled together in the retriever. Compare single-query dense, multi-query dense, hybrid, and combined modes under identical conditions, accounting for Groq cost and latency. Add timeouts or broader failure handling if API resilience is needed.

### Verification

Offline tests are present in `tests/test_multi_query.py` and `tests/test_retriever.py`. The saved `evaluation/results/multi_query.json` reports 18 questions at `k=5`, threshold 0.65: hit rate@k 0.857, MRR 0.750, precision@k 0.365, and refusal accuracy 0.25. No tests or evaluation were run while writing this entry.

## 2026-11-30 - Agentic RAG with corrective retrieval (CRAG)

### What changed

- `src/agent/rag_graph.py` adds a LangGraph workflow that retrieves evidence, generates an answer when qualifying chunks are found, rewrites the search query and retries when none are found, and refuses after the configured retry limit.
- The graph keeps the original question for answer generation while updating a separate search query for retries. Query rewriting uses Groq by default and falls back to the previous query for handled API errors.
- `ask.py` adds `--agent` and `--max-retries` options. Agent mode can be combined with the existing MMR and hybrid retrieval options.
- `tests/test_rag_graph.py` covers a direct hit, a successful rewritten retry, refusal after retries, and empty-question validation using injected fake functions.

### Why

The basic RAG path can return no evidence when the user's wording does not match repository vocabulary. A corrective retrieval loop gives the system one or more chances to sharpen its search before it gives up, while retaining an explicit refusal when retrieval still finds nothing.

### How it works

The graph starts with the original question as `current_query`. After retrieval, any chunks that passed the retriever's score threshold route directly to answer generation. An empty result routes to query rewriting while `retry_count` is below `max_retries`; the rewritten query is then retrieved. Once retries are exhausted, the graph returns a refusal. The generator receives the original user question and numbered evidence blocks from the final retrieval.

### What I learned

- Separating the user question from the retrieval query lets search wording change without changing the request being answered.
- Conditional graph edges make the answer, retry, and refusal paths explicit; dependency injection makes those paths testable without live LLM calls.
- A retry only helps if the rewrite changes retrieval results. Falling back to the previous query preserves availability but can repeat an unsuccessful search.
- This workflow treats the presence of threshold-passing chunks as its evidence grade; it does not independently assess whether those chunks actually support the question.

### Limitations and next steps

The default rewriter depends on Groq, adding API latency and cost when the first retrieval misses. The graph grades evidence only by whether retrieval returned chunks, so a future step could evaluate support quality before generation. Compare agent mode with the direct path on answerable and unanswerable questions, recording retrieval attempts, latency, and answer quality.

### Verification

Offline tests for the graph are present in `tests/test_rag_graph.py`, but no test or evaluation run was performed while recording this entry.

## 2026-12-03 - Multi-tenant HTTP ingestion and repository queries

### What changed

- `src/api/app.py` exposes `/health`, `/ingest`, and `/ask`. The ingest and ask endpoints require the `X-API-Key` header; the development fallback is `dev-secret-key`, and deployments can set `INTERNAL_API_KEY`.
- `POST /ingest` accepts a `repo_id` plus a public HTTPS GitHub, GitLab, or Bitbucket `repo_url`. `src/ingestion/service.py` shallow-clones the repository into a temporary directory, chunks and embeds supported files, and stores them in a Chroma collection selected from the `repo_id`.
- `POST /ask` must use the same `repo_id`. The API resolves that tenant's collection, builds and reuses a retriever/agent graph, and returns an answer with source paths, line ranges, scores, retry count, and cache status.
- Re-ingestion replaces the collection's chunks and invalidates that tenant's cached answers and graph. `README.md` now documents the API startup and the ingest-then-ask workflow.

### Why

The API previously made it unclear whether `repo_id` was a Git URL or a local path, and an ask request alone did not explain how repository content reached the vector index. Explicitly documenting the two-step HTTP flow makes the identifier, source URL, and local CLI indexing workflows distinct.

### How it works

`repo_id` is a tenant identifier, not a repository location. `sanitize_collection_name` maps it to a Chroma-compatible collection name. `/ingest` takes the remote repository location in `repo_url`; `/ask` uses the ID to select the corresponding collection. For local folders, use `src.ingestion.indexer` and the CLI/Python query path instead of `/ingest`.

### What I learned

- In a multi-tenant retrieval API, tenant identity must select the storage collection, not merely distinguish cache entries.
- Ingestion and querying are separate operations: indexing creates the evidence store, while `/ask` only retrieves from an existing collection.
- Normalizing IDs for a storage system can create collisions, so callers should use simple, unique IDs and the service should treat the normalized value as the collection identity.

### Limitations and next steps

- The API ingestion endpoint only accepts public HTTPS Git URLs and has a 120-second clone timeout; it does not accept local paths or authenticated private repositories.
- `repo_id` normalization can map distinct strings to the same collection; uniqueness should be enforced at the caller or with a persistent ID-to-collection mapping.
- `chroma_db` must be persisted when running in Docker, or indexed collections will not survive container replacement.
- The in-memory graph and answer cache are process-local and are lost on restart; multi-worker deployments would need shared cache/coordination or accept per-worker state.

### Verification

`README.md`, `src/api/app.py`, `src/ingestion/service.py`, `Dockerfile`, `.dockerignore`, and `tests/test_api.py` were reviewed to align the instructions with the implementation. No tests or live API calls were run while recording this documentation update.

## 2026-12-07 - Kafka-based asynchronous repository ingestion

### What changed

- `src/infra/kafka_worker.py` consumes repository ingestion requests from a configurable Kafka topic, validates each payload, indexes the remote repository into a collection derived from `repo_id`, invalidates cached answers, and publishes a `READY` or `FAILED` status event.
- The worker disables automatic offset commits and commits after processing and status publication. `src/infra/kafka_test_producer.py` provides a CLI for submitting a request keyed by repository ID.
- `docker-compose.yml` provides local Redis and single-node Kafka services. The README now documents the optional worker setup, environment variables, request flow, and its at-least-once processing behavior.

### Why

The HTTP `/ingest` endpoint performs ingestion within the request lifecycle. A Kafka queue provides an alternative for callers that want to submit a job and receive a later status event, while allowing worker processes to share the ingestion load.

### How it works

The worker uses `repo.ingest.requested`, `repo.ingest.status`, and consumer group `rag-ingestion-workers` by default; each can be configured through environment variables. It clones and indexes through `ingest_github_url`, using a Chroma collection selected from the sanitized repository ID. On success, it invalidates the repo's answer cache and sends status JSON with indexed file and chunk counts. The producer and status messages use `repo_id` as the Kafka key, preserving per-key partition ordering. Offsets are committed only after processing returns, including after the status publisher confirms the status send.

### What I learned

- Kafka keys determine partition placement and ordering scope; they do not by themselves guarantee exactly-once processing.
- Manual offset commits reduce the chance of losing an unfinished request, but a crash after side effects and before commit can repeat the job. Ingestion and cache invalidation should therefore tolerate retries.
- Cache invalidation only reaches the API process when both processes use the same Redis instance. In-memory fallback caches are process-local and cannot provide cross-process invalidation.
- A request queue and a status topic separate job submission from completion, but callers need to correlate status events using the repository ID and any application-level job tracking they add.

### Limitations and next steps

The worker currently has no dead-letter topic, retry/backoff policy, schema/version validation, or persistent job state beyond Kafka offsets. Malformed JSON may fail in the Kafka deserializer before `process_ingest_event` can publish a failure status. `repo_id` is used as the status key, so multiple jobs for one repository are ordered but are not uniquely identified. The provided Compose setup is single-node development infrastructure; production needs secured and durable broker/cache configuration and operational monitoring.

### Verification

Reviewed `src/infra/kafka_worker.py`, `src/infra/kafka_test_producer.py`, `src/infra/cache.py`, `docker-compose.yml`, and the related tests to document the implemented flow. No tests, Docker services, Kafka broker, or live ingestion were run while making this documentation update.

## 2026-12-10 - Full-stack Docker setup with MySQL

### What changed

- `docker-compose.yml` now defines MySQL 8, Redis, Kafka, the FastAPI service, its Kafka ingestion worker, and an AuthRagServer service built from a configurable sibling repository path (`AUTH_SERVER_PATH`, defaulting to `../AuthRagServer`).
- `infra/mysql/init.sql` initializes `auth_db` and `core_db` with user/role, repository, and chat-message tables. Compose publishes MySQL on host port 3307 and adds health checks and named data volumes for the stateful services.
- The API and worker use Compose service names for Redis and Kafka and share Chroma and FastEmbed cache volumes. The README documents environment setup, building and starting the stack, health checks, ports, logs, and shutdown commands.
- The Docker build installs Python dependencies from the cleaned `requirements.txt`; the image includes Git and build tools, runs as a non-root user, and defines an API health check.

### Why

The project needed a repeatable local setup that starts its AI API and ingestion infrastructure alongside the authentication service and its relational database, without requiring each service's language toolchain on the host.

### How it works

Compose builds the auth service from the sibling checkout and builds one Python image used by both the API and Kafka worker. Health-based dependencies delay the auth service until MySQL is ready and the worker until the API, Redis, and Kafka have started. Named volumes retain MySQL, Redis, Kafka, Chroma, and FastEmbed data across container recreation. MySQL's initialization script runs when its data directory is first created; changing the script does not automatically migrate an existing volume.

### What I learned

- Containers connect to one another through Compose service DNS names and internal ports, while host tools use published ports such as 3307 for MySQL and 9092 for Kafka.
- Sharing the Chroma volume lets the API and worker access the same index, and shared Redis lets worker-side cache invalidation reach the API.
- Container startup order alone does not mean a dependency is ready; health checks make readiness conditions explicit.
- Named volumes preserve state through `docker compose down`; `docker compose down -v` removes it and resets the local data.

### Limitations and next steps

The guide requires Docker Desktop and a separate AuthRagServer checkout in the expected relative path unless `AUTH_SERVER_PATH` is set. The supplied database credentials and unauthenticated local infrastructure ports are development settings. The MySQL script provides first-start schema creation, not ongoing schema migrations. Validate the full startup on a clean machine and consider production credentials, network security, and migration tooling before deployment.

### Verification

Reviewed `docker-compose.yml`, `Dockerfile`, `requirements.txt`, `infra/mysql/init.sql`, and the README startup guide against the documented service topology. No Docker build, container startup, health check, or test suite was run while recording this entry.
