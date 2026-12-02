"""RAGAS-style LLM-as-a-Judge evaluator (pure Python + Groq, zero pyarrow/pandas).

Computes:
    - Faithfulness: fraction of claims in the answer supported by retrieved chunks.
    - Context Precision: Average Precision of relevant chunks in the ranked top-k list.

Usage:
    python -m src.evaluation.ragas_eval "evaluation\questions_intelligent_db_query_agent.json" --limit 3
"""

import argparse
import json
import os
import re
import sys
import time
from groq import RateLimitError
from dotenv import load_dotenv

from src.agent.rag_graph import build_rag_graph, run_agentic_rag
from src.evaluation.runner import load_questions
from src.ingestion.embedder import FastEmbedEmbedder
from src.ingestion.vector_store import VectorStore
from src.retrieval.generator import _get_client
from src.retrieval.retriever import DEFAULT_K, Retriever

_FAITHFULNESS_PROMPT = (
    "You are a strict RAG evaluator. Given a CONTEXT and an ANSWER, "
    "break the answer into atomic factual claims and check whether each claim "
    "is directly supported by the CONTEXT.\n"
    'Return ONLY valid JSON: {"total_claims": int, "supported_claims": int, "reason": "short summary"}'
)

_PRECISION_PROMPT = (
    "You are a strict RAG evaluator. Given a QUESTION and numbered CONTEXT chunks, "
    "mark each chunk as relevant (true) if it helps answer the question, else false.\n"
    'Return ONLY valid JSON: {"relevance": [true, false, ...]} '
    "(the list length MUST match the number of chunks)."
)


def _call_judge_json(system_prompt: str, user_prompt: str, model: str, retries: int = 3) -> dict:
    """Calls Groq at temperature 0.0, retrying automatically if we hit the TPM rate limit."""
    client = _get_client()
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=model,
                temperature=0.0,
            )
            raw = (response.choices[0].message.content or "").strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                raise ValueError(f"Judge did not return JSON: {raw[:120]}")
            return json.loads(match.group(0))
        except RateLimitError:
            if attempt == retries - 1:
                raise
            wait = 5 * (attempt + 1)  # 5s, then 10s
            print(f"  [Rate limit hit — waiting {wait}s before retry...]")
            time.sleep(wait)


def score_faithfulness(answer: str, contexts: list[str], model: str) -> float:
    """RAGAS Faithfulness = supported_claims / total_claims."""
    if not contexts or not answer.strip():
        return 0.0
    joined = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, start=1))
    data = _call_judge_json(
        _FAITHFULNESS_PROMPT,
        f"CONTEXT:\n{joined}\n\nANSWER:\n{answer}",
        model=model,
    )
    total = max(1, int(data.get("total_claims", 1)))
    supported = max(0, min(total, int(data.get("supported_claims", 0))))
    return supported / total


def score_context_precision(question: str, contexts: list[str], model: str) -> float:
    """RAGAS Context Precision = Average Precision across ranked retrieved chunks."""
    if not contexts:
        return 0.0
    joined = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, start=1))
    data = _call_judge_json(
        _PRECISION_PROMPT,
        f"QUESTION: {question}\n\nCONTEXT CHUNKS ({len(contexts)} total):\n{joined}",
        model=model,
    )
    flags = [bool(x) for x in data.get("relevance", [])][: len(contexts)]
    if not flags:
        return 0.0

    # Average Precision: rewards relevant chunks ranked higher (slot 1 > slot 5)
    hits = 0
    precision_sum = 0.0
    for rank, is_rel in enumerate(flags, start=1):
        if is_rel:
            hits += 1
            precision_sum += hits / rank
    return (precision_sum / hits) if hits > 0 else 0.0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate generated RAG answers using Groq as LLM judge.")
    parser.add_argument("questions", help="Path to questions JSON file")
    parser.add_argument("--db", default="chroma_db", help="ChromaDB folder (default: chroma_db)")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help=f"Chunks to retrieve (default: {DEFAULT_K})")
    parser.add_argument("--min-score", type=float, default=0.65, help="Minimum cosine similarity (default: 0.65)")
    parser.add_argument("--limit", type=int, default=3, help="Number of answerable questions to evaluate (default: 3)")
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="Groq judge model")
    args = parser.parse_args(argv)

    if args.limit < 0:
        print("Error: --limit must be zero or greater.")
        return 1

    load_dotenv(override=True)
    if not os.environ.get("GROQ_API_KEY"):
        print("Error: GROQ_API_KEY is missing. Set it in the shell or project-root .env.")
        return 1

    questions = load_questions(args.questions)
    answerable = [q for q in questions if q["expected_files"]][: args.limit]
    if not answerable:
        print("Error: no answerable questions were selected for evaluation.")
        return 1

    embedder = FastEmbedEmbedder()
    store = VectorStore(args.db, embedding_model=embedder.name)
    if store.count() == 0:
        print(f"Error: database '{args.db}' is empty. Run src.ingestion.indexer first.")
        return 1
    retriever = Retriever(embedder, store, k=args.k, min_score=args.min_score, use_mmr=True)
    graph = build_rag_graph(retriever)

    rows = []
    for q in answerable:
        print(f"Evaluating {q['id']}: {q['question']}")
        state = run_agentic_rag(graph, q["question"], max_retries=1)
        contexts = [c.text for c in state["chunks"]]

        faith = score_faithfulness(state["answer"], contexts, model=args.model)
        prec = score_context_precision(q["question"], contexts, model=args.model)
        rows.append((q["id"], faith, prec))

    print("\n--- RAGAS-Style Evaluation Results ---")
    print(f"{'id':<8}{'faithfulness':>14}{'context_precision':>20}")
    for qid, faith, prec in rows:
        print(f"{qid:<8}{faith:>14.2f}{prec:>20.2f}")

    avg_faith = sum(r[1] for r in rows) / len(rows)
    avg_prec = sum(r[2] for r in rows) / len(rows)
    print("-" * 42)
    print(f"{'AVG':<8}{avg_faith:>14.2f}{avg_prec:>20.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
