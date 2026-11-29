"""Agentic RAG (CRAG) workflow built with LangGraph.

Flow:
    retrieve -> (grade) -> generate
                        -> rewrite -> retrieve (up to max_retries)
                        -> refuse  (if still weak after retries)
"""

from typing import Any, Callable, TypedDict
from groq import APIConnectionError, APIError, RateLimitError
from langgraph.graph import END, START, StateGraph

from src.retrieval.generator import _get_client, generate_answer

_REWRITE_PROMPT = (
    "You are a search query optimizer for a software codebase. "
    "The previous search query did not return strong code matches. "
    "Rewrite it into a single, sharper technical search query using likely "
    "file names, class names, or code concepts. Return ONLY the rewritten query."
)


class AgentState(TypedDict):
    """Shared state passed between every node in the LangGraph workflow."""

    question: str            # Original user question (never modified)
    current_query: str       # Query used in the current retrieve step (updated on retry)
    chunks: list[Any]        # Retrieved SearchResult objects that passed min_score
    retry_count: int         # How many times we have rewritten and retried so far
    max_retries: int         # Maximum allowed rewrites (default: 1)
    answer: str              # Final answer or refusal message
    status: str              # "answered" or "refused"


def default_rewriter(question: str, previous_query: str, model: str = "openai/gpt-oss-20b") -> str:
    """Uses Groq to rewrite a weak query into a sharper technical search query."""
    try:
        client = _get_client()
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": _REWRITE_PROMPT},
                {
                    "role": "user",
                    "content": f"Original question: {question}\nPrevious weak query: {previous_query}",
                },
            ],
            model=model,
            temperature=0.2,
        )
        rewritten = (response.choices[0].message.content or "").strip()
        return rewritten or previous_query
    except (RateLimitError, APIConnectionError, APIError, ValueError):
        # Safe fallback: never crash the graph if Groq fails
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
    """Builds and compiles the Agentic RAG LangGraph application.

    Dependency injection (`rewriter_fn`, `generator_fn`) lets pytest test
    every branch completely offline with zero Groq API calls.
    """
    rewrite_query = rewriter_fn or default_rewriter
    generate = generator_fn or generate_answer

    # --- Node 1: Retrieve ---
    def retrieve_node(state: AgentState) -> dict:
        result = retriever.retrieve(state["current_query"])
        return {"chunks": list(result.chunks)}

    # --- Node 2: Rewrite (CRAG corrective step) ---
    def rewrite_node(state: AgentState) -> dict:
        new_query = rewrite_query(state["question"], state["current_query"])
        return {
            "current_query": new_query,
            "retry_count": state["retry_count"] + 1,
        }

    # --- Node 3: Generate ---
    def generate_node(state: AgentState) -> dict:
        context = _format_context(state["chunks"])
        # Always answer the ORIGINAL user question, even if we rewrote the search query
        answer = generate(state["question"], context)
        return {"answer": answer, "status": "answered"}

    # --- Node 4: Refuse ---
    def refuse_node(state: AgentState) -> dict:
        return {
            "answer": "I could not find relevant information in the repository to answer your question.",
            "status": "refused",
        }

    # --- Conditional Edge: Grade & Route ---
    def route_after_retrieve(state: AgentState) -> str:
        # If retriever returned at least one chunk above min_score, we have evidence -> generate!
        if state["chunks"]:
            return "generate"
        # Otherwise, if we still have retries left -> rewrite and try again
        if state["retry_count"] < state["max_retries"]:
            return "rewrite"
        # Out of retries and still no strong chunks -> refuse cleanly
        return "refuse"

    # Assemble the graph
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
    graph.add_edge("rewrite", "retrieve")  # Loop back after rewriting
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