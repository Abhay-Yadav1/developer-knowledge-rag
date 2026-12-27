"""Agentic RAG (CRAG) workflow built with LangGraph.

Flow:
    retrieve -> (grade) -> generate
                        -> rewrite -> retrieve (up to max_retries)
                        -> refuse  (if still weak after retries)
"""

import logging
from typing import Any, Callable, TypedDict
from groq import APIConnectionError, APIError, AuthenticationError, RateLimitError
from langgraph.graph import END, START, StateGraph

from src.retrieval.generator import LLMServiceError, _get_client, _get_default_model, generate_answer

logger = logging.getLogger(__name__)

_REWRITE_PROMPT = (
    "You are a search query optimizer for a software codebase vector store. "
    "The previous natural-language query returned weak matches. "
    "Rewrite it into a short, code-focused search query containing likely symbols, "
    "annotations, or filenames (for example: for 'entry point', include 'main public static void "
    "SpringBootApplication app.py index.ts server'; for 'summary' or 'architecture', include "
    "'README controller service repository entity model config'). "
    "Return ONLY the rewritten search query with no explanation."
)


class AgentState(TypedDict):
    """Shared state passed between every node in the LangGraph workflow."""

    question: str
    current_query: str
    chunks: list[Any]
    retry_count: int
    max_retries: int
    answer: str
    status: str


def default_rewriter(question: str, previous_query: str, model: str | None = None) -> str:
    """Uses Groq to rewrite a weak query into a sharper code-focused search query."""
    try:
        client = _get_client()
        chosen_model = model or _get_default_model()
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": _REWRITE_PROMPT},
                {
                    "role": "user",
                    "content": f"Original question: {question}\nPrevious weak query: {previous_query}",
                },
            ],
            model=chosen_model,
            temperature=0.2,
        )
        rewritten = (response.choices[0].message.content or "").strip()
        logger.info("CRAG query rewritten: '%s' -> '%s'", previous_query, rewritten)
        return rewritten or previous_query
    except (AuthenticationError, RateLimitError, APIConnectionError, APIError, LLMServiceError, ValueError) as exc:
        logger.warning("CRAG rewriter failed (%s); falling back to previous query.", exc)
        return previous_query


def _format_context(chunks: list[Any]) -> str:
    """Formats retrieved chunks into numbered [1], [2]... blocks for the generator."""
    blocks = []
    for idx, c in enumerate(chunks, start=1):
        blocks.append(f"[{idx}] {c.file_path} (L{c.start_line}-L{c.end_line})\n{c.text}")
    return "\n\n".join(blocks)


def build_rag_graph(
    retriever: Any,
    rewriter_fn: Callable[[str, str], str] | None = None,
    generator_fn: Callable[[str, str], str] | None = None,
):
    """Builds and compiles the Agentic RAG LangGraph application."""
    rewrite_query = rewriter_fn or default_rewriter
    generate = generator_fn or generate_answer

    def retrieve_node(state: AgentState) -> dict:
        result = retriever.retrieve(state["current_query"])
        chunks = list(result.chunks)
        top_scores = [round(float(c.score), 3) for c in chunks[:5]]
        logger.info(
            "Retrieve query='%s' (retry=%d) -> %d chunks, scores=%s",
            state["current_query"],
            state["retry_count"],
            len(chunks),
            top_scores,
        )
        return {"chunks": chunks}

    def rewrite_node(state: AgentState) -> dict:
        new_query = rewrite_query(state["question"], state["current_query"])
        return {
            "current_query": new_query,
            "retry_count": state["retry_count"] + 1,
        }

    def generate_node(state: AgentState) -> dict:
        context = _format_context(state["chunks"])
        answer = generate(state["question"], context)
        return {"answer": answer, "status": "answered"}

    def refuse_node(state: AgentState) -> dict:
        logger.info("Refusing question='%s' after %d retries (0 chunks above min_score).",
                    state["question"], state["retry_count"])
        return {
            "answer": "I could not find relevant information in the repository to answer your question.",
            "status": "refused",
        }

    def route_after_retrieve(state: AgentState) -> str:
        if state["chunks"]:
            return "generate"
        if state["retry_count"] < state["max_retries"]:
            return "rewrite"
        return "refuse"

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("generate", generate_node)
    graph.add_node("refuse", refuse_node)

    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "refuse": "refuse",
        },
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("refuse", END)

    return graph.compile()


def run_agentic_rag(graph, question: str, max_retries: int = 1) -> AgentState:
    """Helper to invoke the compiled graph with clean initial state."""
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    initial_state: AgentState = {
        "question": question.strip(),
        "current_query": question.strip(),
        "chunks": [],
        "retry_count": 0,
        "max_retries": max_retries,
        "answer": "",
        "status": "",
    }
    return graph.invoke(initial_state)