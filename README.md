# Developer Knowledge RAG — Multi-Tenant Codebase Q&A SaaS

A production-grade, multi-tenant **Retrieval-Augmented Generation (RAG)** microservices platform that lets developers index public Git repositories asynchronously and ask technical questions with **clickable file & line-level GitHub citations**.

Built across **Java 21 (Spring Boot 3.5)**, **Python 3.11 (FastAPI + LangGraph)**, and **React + TypeScript (Tailwind v4)**, orchestrated with **Docker Compose** and **Kubernetes**.

---

## System Architecture

```mermaid
flowchart TB
    Browser["Browser (React + TypeScript + Tailwind v4)"]

    subgraph Edge["Frontend Layer"]
        FE["rag-frontend (Nginx SPA :5173)"]
    end

    subgraph Auth["Identity & Access Layer"]
        AS["AuthRagServer (Spring Auth Server :9000)<br/>OAuth2 PKCE + RS256 JWT + JWKS"]
        AuthDB[("MySQL 8 — auth_db")]
    end

    subgraph Core["Application Orchestration Layer"]
        CB["RagCoreBackend (Spring Boot 3.5 + MyBatis :8080)<br/>JWT Verification + Ownership + Rate Limiting"]
        CoreDB[("MySQL 8 — core_db")]
    end

    subgraph Async["Event & Cache Infrastructure"]
        Kafka["Apache Kafka (KRaft :9092 / :29092)<br/>repo.ingest.requested / repo.ingest.status"]
        Redis[("Redis 7 (:6379)<br/>Daily Quota + Answer Cache")]
    end

    subgraph AI["AI & Vector Microservices"]
        API["rag-ai-api (FastAPI + LangGraph CRAG :8000)<br/>X-API-Key Protected"]
        Worker["rag-kafka-worker (Python Async Worker)<br/>Shallow Clone -> Chunk -> FastEmbed"]
        Chroma[("ChromaDB<br/>Isolated Repo Collections")]
        Groq["Groq LLM API"]
    end

    Browser -->|HTTPS / OAuth2 PKCE| FE
    Browser -->|Login & Token Exchange| AS
    Browser -->|Bearer RS256 JWT| CB

    AS --> AuthDB
    CB -->|Fetch Public Key /oauth2/jwks| AS
    CB --> CoreDB
    CB -->|Atomic INCR Rate Limit| Redis
    CB -->|Publish Ingest Event| Kafka
    Kafka -->|Consume Status Event| CB
    CB -->|POST /ask + X-API-Key| API

    Kafka -->|Consume Ingest Event| Worker
    Worker -->|Publish READY/FAILED| Kafka
    Worker -->|Write Embeddings| Chroma

    API -->|Check/Write Answer Cache| Redis
    API -->|Vector Search| Chroma
    API -->|Corrective RAG Synthesis| Groq
```

---

## Key Engineering Highlights

* **Zero-Secret Browser Auth (OAuth2 + PKCE + RS256):** Dedicated `AuthRagServer` issues asymmetric RS256 JWTs backed by persistent PEM keys and a public `/oauth2/jwks` endpoint. The React SPA uses Web Crypto API PKCE (`S256`) with zero client secrets in browser memory.
* **Strict Multi-Tenant Isolation:**
  * Separate MySQL schemas (`auth_db` and `core_db`) prevent cross-service table coupling.
  * Every Core Backend SQL query filters by `user_id` extracted exclusively from the verified JWT—never from request bodies.
  * Every indexed repository lives in its own isolated ChromaDB collection (`repo_<uuid>`).
* **Event-Driven Async Ingestion (Apache Kafka):** Submitting a repository returns `202 Accepted` immediately while publishing to `repo.ingest.requested`. The Python worker performs shallow `git clone`, code chunking, and FastEmbed vectorization, then emits `READY`/`FAILED` stats back on `repo.ingest.status` for Spring Boot to persist in MySQL.
* **Corrective RAG + Distributed Caching:** FastAPI runs a LangGraph retrieval/grading/synthesis flow backed by Groq LLM and `RedisAnswerCache` (delivering sub-100ms repeat responses), while Spring Boot enforces per-user daily ask quotas using atomic Redis `INCR` + 24h TTL (`429 Too Many Requests`).
* **Cross-Language Resilience:** Kafka messages use plain JSON over `StringSerializer`/`StringDeserializer` + Jackson `ObjectMapper` to avoid Java-specific `__TypeId__` coupling between Spring Boot and Python.

---

## Services & Port Map

| Service | Tech Stack | Host Port | Responsibility |
| :--- | :--- | :--- | :--- |
| **`rag-frontend`** | React, TypeScript, Vite, Tailwind v4, Nginx | `5173` | PKCE login, repo dashboard with auto-polling, chat UI with clickable GitHub line citations |
| **`rag-auth-server`** | Java 21, Spring Boot 3.5.12, Spring Authorization Server | `9000` | User registration, OAuth2 PKCE issuance, RS256 JWKS endpoint |
| **`rag-core-backend`** | Java 21, Spring Boot 3.5.12, MyBatis 3.0.5, Spring Kafka | `8080` | Resource Server, repo CRUD, chat persistence, Redis rate limiting, FastAPI `RestClient` |
| **`rag-ai-api`** | Python 3.11, FastAPI, LangGraph, FastEmbed, ChromaDB, Groq | `8000` | Internal RAG Q&A API (`/ask`, `/health`) protected by `X-API-Key` |
| **`rag-kafka-worker`** | Python 3.11, `kafka-python`, FastEmbed, ChromaDB | — | Async Git cloning, code splitting, embedding, and status publishing |
| **`rag-mysql`** | MySQL 8.0 | `3307` | Hosts isolated `auth_db` and `core_db` schemas |
| **`rag-redis`** | Redis 7 Alpine | `6379` | Per-user daily ask rate limiting & distributed RAG answer cache |
| **`rag-kafka`** | Apache Kafka (KRaft mode) | `9092` | Async ingestion event backbone (`repo.ingest.requested` / `repo.ingest.status`) |

---

## Project Repositories

Clone all four repositories (recommended under the same parent directory, or override paths in `.env`):

1. `developer-knowledge-rag` — FastAPI AI service, Kafka worker, MySQL `init.sql`, `docker-compose.yml`, and `k8s/` manifests
2. `AuthRagServer` — Spring Authorization Server
3. `RagCoreBackend` — Spring Boot + MyBatis Core API
4. `rag-frontend` — React + TypeScript + Tailwind SPA

---

## Quick Start: Docker Compose (Any Laptop)

Run the entire 8-container stack with zero local Java, Maven, Python, or Node setup.

### Prerequisites
* **Docker Desktop** installed and running.
* A free **Groq API Key**.

### 1. Generate Persistent RSA Keys (One-Time per Machine)
Inside `AuthRagServer` (use Git Bash on Windows or any Linux/macOS shell):

```bash
mkdir -p keys
openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out keys/private.pem
openssl rsa -pubout -in keys/private.pem -out keys/public.pem
```
*(Ensure `keys/` is listed in both `.gitignore` and `.dockerignore`.)*

### 2. Configure Environment Variables
Create a `.env` file in the root of `developer-knowledge-rag` (this file is gitignored):

```env
GROQ_API_KEY=gsk_your_actual_groq_api_key
INTERNAL_API_KEY=dev-secret-key

# Paths to sibling repos (use forward slashes on Windows)
AUTH_SERVER_PATH=../AuthRagServer
CORE_BACKEND_PATH=../RagCoreBackend
FRONTEND_PATH=../rag-frontend
```

### 3. Build & Launch All 8 Containers
Run inside `developer-knowledge-rag`:

```powershell
# First run or after Dockerfile/code changes
docker compose up -d --build

# Daily start (reuses existing images & persistent volumes)
docker compose up -d
```

### 4. Verify Stack Health
Wait ~20 seconds after startup, then verify:

```powershell
docker ps
curl.exe http://localhost:9000/api/auth/health
curl.exe http://localhost:9000/oauth2/jwks
curl.exe http://localhost:8080/api/health
curl.exe http://localhost:8000/health
```

Open **`http://localhost:5173`** in your browser $\rightarrow$ **Create Account** $\rightarrow$ **Sign In with DevRAG SSO** $\rightarrow$ **Add Repo** $\rightarrow$ **Ask Questions**.

### 5. Lifecycle Commands
```powershell
# Stream logs for any service
docker logs -f rag-core-backend
docker logs -f rag-kafka-worker

# Stop all containers (preserves MySQL, Redis, ChromaDB, and FastEmbed volumes)
docker compose down

# Stop and wipe all volumes (clean slate)
docker compose down -v
```

---

## Kubernetes Deployment (`k8s/`)

Production-style manifests live in `developer-knowledge-rag/k8s/`:

* `00-namespace-config.yaml` — `devrag` Namespace, `devrag-config` ConfigMap, `devrag-secrets` template, and `mysql-init-sql` ConfigMap
* `01-infra.yaml` — MySQL 8 (+ `5Gi` PVC), Redis 7, Apache Kafka KRaft
* `02-microservices.yaml` — All 5 app Deployments & Services with liveness/readiness probes, resource requests/limits, and `chroma-pvc`
* `03-ingress-hpa.yaml` — NGINX Ingress routing + HorizontalPodAutoscaler (`2–5` replicas at 70% CPU) for `core-backend`

### Local Cluster Deployment (Docker Desktop Kubernetes / Minikube)

```powershell
# 1. Create namespace & mount persistent RSA keys as a Kubernetes Secret
kubectl create namespace devrag
kubectl create secret generic auth-rsa-keys -n devrag `
  --from-file=private.pem=path/to/AuthRagServer/keys/private.pem `
  --from-file=public.pem=path/to/AuthRagServer/keys/public.pem

# 2. Tag local Docker Compose images for K8s
docker tag developer-knowledge-rag-auth-server:latest devrag-auth-server:latest
docker tag developer-knowledge-rag-core-backend:latest devrag-core-backend:latest
docker tag developer-knowledge-rag-frontend:latest devrag-frontend:latest

# 3. Update secrets locally (never commit real keys), then apply manifests
kubectl apply -f k8s/
kubectl get pods,svc,pvc,hpa -n devrag
```

To test locally without an Ingress controller, run port-forwards in separate terminals:
```powershell
kubectl port-forward -n devrag svc/auth-server 9000:9000
kubectl port-forward -n devrag svc/core-backend 8080:8080
kubectl port-forward -n devrag svc/frontend 5173:80
```

To tear down the cluster and free laptop resources:
```powershell
kubectl delete namespace devrag
```

---

## Core API Reference

### AuthRagServer (`:9000`)
| Method | Endpoint | Auth | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/auth/register` | Public | Register a new user in `auth_db` (`BCrypt`) |
| `GET` | `/oauth2/authorize` | Session | OAuth2 Authorization Code + PKCE entry point |
| `POST` | `/oauth2/token` | PKCE / Basic | Exchange code for RS256 JWT access token |
| `GET` | `/oauth2/jwks` | Public | Publish RSA public keys for stateless JWT verification |
| `GET` | `/api/auth/health` | Public | Liveness/readiness health probe |

### RagCoreBackend (`:8080`)
| Method | Endpoint | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/me` | Bearer JWT | Decoded user claims (`userId`, `fullName`, `roles`) |
| `POST` | `/api/repos` | Bearer JWT | Create repo (`INDEXING`) & emit Kafka ingest event (`202 Accepted`) |
| `GET` | `/api/repos` | Bearer JWT | List current user's repositories and indexing metrics |
| `DELETE` | `/api/repos/{repoId}` | Bearer JWT | Delete owned repository and cascade chat history |
| `POST` | `/api/repos/{repoId}/ask` | Bearer JWT | Check ownership & Redis quota, call FastAPI RAG, persist Q&A |
| `GET` | `/api/repos/{repoId}/messages` | Bearer JWT | Retrieve persisted Q&A history and source citations |
| `GET` | `/api/quota` | Bearer JWT | Current user's Redis daily ask quota (`usedToday` / `remaining`) |

---

## Production Scaling & Trade-Offs

* **Vector Store Scaling:** In local Docker Compose and single-node Kubernetes, `rag-ai-api` and `rag-kafka-worker` share a `ReadWriteOnce` PVC for embedded ChromaDB. For multi-node production clusters, swap embedded storage to a standalone **Chroma Server**, **Qdrant**, or **pgvector** service so API and worker pods scale horizontally across nodes.
* **Key Rotation & Secrets:** Replace plain Kubernetes `Secret` manifests with **AWS Secrets Manager / External Secrets Operator** or **SealedSecrets**, and rotate RS256 signing keys by publishing overlapping `kid` entries in `/oauth2/jwks`.
* **DevTools Saved-Request Protection:** `AuthRagServer` permits `/.well-known/**`, `/favicon.ico`, and `/error` so Chromium DevTools background probes never overwrite Spring Security's OAuth2 `SavedRequest` during login redirects.