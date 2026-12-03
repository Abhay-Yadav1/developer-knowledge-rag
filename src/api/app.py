"""FastAPI AI Microservice wrapping the LangGraph Agentic RAG pipeline.

Run locally:
    python -m uvicorn src.api.app:app --reload --port 8000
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
from src.ingestion.vector_store import VectorStore
from src.retrieval.retriever import Retriever

load_dotenv(override=True)

CACHE_TTL_SECONDS = 300  # 5 minutes cache (Phase 2 mein iski jagah Redis aayega)


# --- 1. Pydantic Schemas (API Contract) ---

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, description="User question")
    # Multi-tenant ready: Spring Boot har repo ka alag ID bhejega
    repo_id: str = Field(default="default", description="Target repository / tenant ID")
    max_retries: int = Field(default=1, ge=0, le=2, description="Max CRAG query rewrites")


class SourceItem(BaseModel):
    file_path: str
    start_line: int
    end_line: int
    score: float


class AskResponse(BaseModel):
    answer: str
    status: str           # "answered" ya "refused"
    retries: int
    cached: bool = False
    sources: list[SourceItem]


# --- 2. App Factory (Dependency Injection taaki pytest bina Chroma/Groq ke chal sake) ---

def create_app(graph: Any = None, api_key: str | None = None) -> FastAPI:
    expected_key = api_key or os.environ.get("INTERNAL_API_KEY", "dev-secret-key")
    cache: dict[tuple[str, str], tuple[float, AskResponse]] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Startup: agar test se fake graph nahi aaya, toh real pipeline ek baar load karo
        if graph is not None:
            app.state.graph = graph
        else:
            embedder = FastEmbedEmbedder()
            store = VectorStore("chroma_db", embedding_model=embedder.name)
            # Winning config from Modules 4-8: k=5, min_score=0.65, use_mmr=True
            retriever = Retriever(embedder, store, k=5, min_score=0.65, use_mmr=True)
            app.state.graph = build_rag_graph(retriever)
        yield
        # Shutdown cleanup
        cache.clear()

    app = FastAPI(
        title="Developer Knowledge RAG Microservice",
        version="1.0.0",
        lifespan=lifespan,
    )

    # --- 3. Security Dependency (Internal Service-to-Service Auth) ---
    def verify_api_key(x_api_key: str = Header(..., alias="X-API-Key")):
        if x_api_key != expected_key:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    # --- 4. Endpoints ---
    @app.get("/health")
    def health_check():
        """Kubernetes / Docker liveness probe ke liye."""
        return {"status": "ok", "service": "rag-ai-microservice"}

    @app.post("/ask", response_model=AskResponse, dependencies=[Depends(verify_api_key)])
    def ask_question(payload: AskRequest):
        cache_key = (payload.repo_id, payload.question.strip().lower())
        now = time.time()

        # Step A: Pehle cache check karo (0ms latency, 0 Groq cost)
        if cache_key in cache:
            ts, cached_resp = cache[cache_key]
            if now - ts < CACHE_TTL_SECONDS:
                return cached_resp.model_copy(update={"cached": True})
            del cache[cache_key]

        # Step B: Cache miss -> LangGraph Agentic RAG chalao
        state = run_agentic_rag(
            app.state.graph,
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

        # Step C: Result ko cache mein save karo
        cache[cache_key] = (now, response)
        return response

    return app


# Uvicorn is `app` object ko run karega
app = create_app()