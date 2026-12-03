"""Multi-tenant FastAPI AI Microservice for Developer Knowledge RAG.

Endpoints:
    GET  /health  -> Liveness probe for Docker / Kubernetes
    POST /ingest  -> Clones & indexes a Git repo into an isolated Chroma collection
    POST /ask     -> Runs LangGraph Agentic RAG against the requested repo_id
"""

from contextlib import asynccontextmanager
import os
import time
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from src.agent.rag_graph import build_rag_graph, run_agentic_rag
from src.ingestion.embedder import FastEmbedEmbedder
from src.ingestion.service import ingest_github_url, sanitize_collection_name
from src.ingestion.vector_store import VectorStore
from src.retrieval.retriever import Retriever

load_dotenv(override=True)

CACHE_TTL_SECONDS = 300  # 5 minutes cache (Phase 2 mein Redis se replace hoga)


# --- 1. Pydantic Schemas ---

class IngestRequest(BaseModel):
    repo_id: str = Field(..., min_length=1, max_length=64, description="Unique repository ID from Spring Boot")
    repo_url: str = Field(..., min_length=10, max_length=300, description="Public HTTPS Git repository URL")


class IngestResponse(BaseModel):
    repo_id: str
    collection_name: str
    files_indexed: int
    chunks_indexed: int
    status: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, description="User question")
    repo_id: str = Field(default="default", description="Target repository / tenant ID")
    max_retries: int = Field(default=1, ge=0, le=2, description="Max CRAG query rewrites")


class SourceItem(BaseModel):
    file_path: str
    start_line: int
    end_line: int
    score: float


class AskResponse(BaseModel):
    answer: str
    status: str
    retries: int
    cached: bool = False
    sources: list[SourceItem]


# --- 2. App Factory ---

def create_app(
    graph: Any = None,
    ingest_fn: Any = None,
    api_key: str | None = None,
    db_path: str = "chroma_db",
) -> FastAPI:
    expected_key = api_key or os.environ.get("INTERNAL_API_KEY", "dev-secret-key")
    answer_cache: dict[tuple[str, str], tuple[float, AskResponse]] = {}
    tenant_graphs: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.injected_graph = graph
        app.state.embedder = None if graph is not None else FastEmbedEmbedder()
        yield
        answer_cache.clear()
        tenant_graphs.clear()

    app = FastAPI(
        title="Developer Knowledge RAG Microservice",
        version="1.1.0",
        lifespan=lifespan,
    )

    # --- 3. Security Dependency ---
    def verify_api_key(x_api_key: str = Header(..., alias="X-API-Key")):
        if x_api_key != expected_key:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    # --- 4. Multi-Tenant Graph Resolver ---
    def _get_graph(repo_id: str):
        if app.state.injected_graph is not None:
            return app.state.injected_graph

        collection_name = sanitize_collection_name(repo_id)
        if collection_name not in tenant_graphs:
            embedder = app.state.embedder
            store = VectorStore(db_path, embedding_model=embedder.name, collection_name=collection_name)
            if store.count() == 0:
                raise HTTPException(
                    status_code=404,
                    detail=f"Repository '{repo_id}' has not been indexed yet. Call POST /ingest first.",
                )
            retriever = Retriever(embedder, store, k=5, min_score=0.65, use_mmr=True)
            tenant_graphs[collection_name] = build_rag_graph(retriever)

        return tenant_graphs[collection_name]

    # --- 5. Endpoints ---
    @app.get("/health")
    def health_check():
        return {"status": "ok", "service": "rag-ai-microservice"}

    @app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(verify_api_key)])
    def ingest_repo(payload: IngestRequest):
        collection_name = sanitize_collection_name(payload.repo_id)

        try:
            if ingest_fn is not None:
                stats = ingest_fn(payload.repo_url, collection_name)
            else:
                embedder = app.state.embedder
                store = VectorStore(db_path, embedding_model=embedder.name, collection_name=collection_name)
                stats = ingest_github_url(payload.repo_url, store, embedder)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        # Re-indexing ke baad purana graph aur cached answers invalidate karo
        tenant_graphs.pop(collection_name, None)
        stale_keys = [k for k in answer_cache if k[0] == payload.repo_id]
        for k in stale_keys:
            del answer_cache[k]

        return IngestResponse(
            repo_id=payload.repo_id,
            collection_name=collection_name,
            files_indexed=stats["files_indexed"],
            chunks_indexed=stats["chunks_indexed"],
            status="indexed",
        )

    @app.post("/ask", response_model=AskResponse, dependencies=[Depends(verify_api_key)])
    def ask_question(payload: AskRequest):
        cache_key = (payload.repo_id, payload.question.strip().lower())
        now = time.time()

        # Step A: Cache check
        if cache_key in answer_cache:
            ts, cached_resp = answer_cache[cache_key]
            if now - ts < CACHE_TTL_SECONDS:
                return cached_resp.model_copy(update={"cached": True})
            del answer_cache[cache_key]

        # Step B: Target tenant ka graph resolve karke LangGraph agent chalao
        target_graph = _get_graph(payload.repo_id)
        state = run_agentic_rag(
            target_graph,
            payload.question,
            max_retries=payload.max_retries,
        )

        sources = [
            SourceItem(
                file_path=c.file_path,
                start_line=c.start_line,
                end_line=c.end_line,
                score=round(float(c.score), 3),
            )
            for c in state["chunks"]
        ]

        response = AskResponse(
            answer=state["answer"],
            status=state["status"],
            retries=state["retry_count"],
            cached=False,
            sources=sources,
        )

        answer_cache[cache_key] = (now, response)
        return response

    return app


app = create_app()