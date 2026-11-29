"""Offline tests for the LangGraph Agentic RAG (CRAG) workflow."""

from types import SimpleNamespace
import pytest

from src.agent.rag_graph import build_rag_graph, run_agentic_rag
from src.ingestion.vector_store import SearchResult


def _chunk(file_path, text, score=0.85):
    return SearchResult("id1", file_path, 1, 10, "py", text, score)


def test_direct_hit_skips_rewrite():
    rewrite_calls = []

    class FakeRetriever:
        def retrieve(self, query):
            return SimpleNamespace(chunks=[_chunk("agents/query_validator.py", "def validate(): pass")])

    def fake_rewriter(q, prev):
        rewrite_calls.append(prev)
        return "rewritten"

    def fake_generator(q, ctx):
        return f"Answered using {ctx}"

    graph = build_rag_graph(FakeRetriever(), rewriter_fn=fake_rewriter, generator_fn=fake_generator)
    final_state = run_agentic_rag(graph, "How does validation work?", max_retries=1)

    assert final_state["status"] == "answered"
    assert final_state["retry_count"] == 0
    assert rewrite_calls == []  # Fast path: zero rewrite LLM calls!
    assert "query_validator.py" in final_state["answer"]


def test_weak_first_search_triggers_rewrite_and_succeeds():
    queries_seen = []

    class FakeRetriever:
        def retrieve(self, query):
            queries_seen.append(query)
            # First try fails; second try (rewritten query) succeeds
            if query == "AgentState TypedDict graphs/state1.py":
                return SimpleNamespace(chunks=[_chunk("graphs/state1.py", "class AgentState(TypedDict): pass")])
            return SimpleNamespace(chunks=[])

    def fake_rewriter(q, prev):
        return "AgentState TypedDict graphs/state1.py"

    def fake_generator(q, ctx):
        return f"Found state in {ctx}"

    graph = build_rag_graph(FakeRetriever(), rewriter_fn=fake_rewriter, generator_fn=fake_generator)
    final_state = run_agentic_rag(graph, "How is graph state defined?", max_retries=1)

    assert final_state["status"] == "answered"
    assert final_state["retry_count"] == 1
    assert queries_seen == ["How is graph state defined?", "AgentState TypedDict graphs/state1.py"]
    assert "state1.py" in final_state["answer"]


def test_unanswerable_refuses_after_max_retries():
    class EmptyRetriever:
        def retrieve(self, query):
            return SimpleNamespace(chunks=[])

    def fake_rewriter(q, prev):
        return f"{prev} refined"

    def fail_if_called(q, ctx):
        raise AssertionError("Generator must not be called on refusal")

    graph = build_rag_graph(EmptyRetriever(), rewriter_fn=fake_rewriter, generator_fn=fail_if_called)
    final_state = run_agentic_rag(graph, "How do I bake a chocolate cake?", max_retries=1)

    assert final_state["status"] == "refused"
    assert final_state["retry_count"] == 1
    assert "could not find" in final_state["answer"].lower()


def test_empty_question_raises_value_error():
    class DummyRetriever:
        def retrieve(self, query):
            return SimpleNamespace(chunks=[])

    graph = build_rag_graph(DummyRetriever())
    with pytest.raises(ValueError):
        run_agentic_rag(graph, "   ")