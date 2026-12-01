"""RAGAS evaluation runner: scores end-to-end generated answers using Groq as judge.

Usage:
    python -m src.evaluation.ragas_eval "evaluation\questions_intelligent_db_query_agent.json" --limit 3
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference

from src.agent.rag_graph import build_rag_graph, run_agentic_rag
from src.evaluation.runner import load_questions
from src.ingestion.embedder import FastEmbedEmbedder
from src.ingestion.vector_store import VectorStore
from src.retrieval.retriever import DEFAULT_K, Retriever


def build_ragas_samples(questions, graph, limit=3):
    """Runs the LangGraph agent on answerable questions and packs RAGAS samples."""
    # Only evaluate answerable questions (unanswerable ones are already tested by refusal_accuracy)
    answerable = [q for q in questions if q["expected_files"]][:limit]
    samples = []

    for q in answerable:
        print(f"Running agent on {q['id']}: {q['question']}")
        state = run_agentic_rag(graph, q["question"], max_retries=1)

        # RAGAS expects retrieved_contexts as a list of plain text strings
        contexts = [c.text for c in state["chunks"]]

        samples.append(
            SingleTurnSample(
                user_input=q["question"],
                retrieved_contexts=contexts,
                response=state["answer"],
            )
        )
    return samples


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate generated RAG answers using RAGAS.")
    parser.add_argument("questions", help="Path to questions JSON file")
    parser.add_argument("--db", default="chroma_db", help="ChromaDB folder (default: chroma_db)")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help=f"Chunks to retrieve (default: {DEFAULT_K})")
    parser.add_argument("--min-score", type=float, default=0.65, help="Minimum cosine similarity (default: 0.65)")
    # Default limit=3 keeps Groq API calls low and finishes in ~20 seconds
    parser.add_argument("--limit", type=int, default=3, help="Number of answerable questions to evaluate (default: 3)")
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="Groq judge model")
    args = parser.parse_args(argv)

    load_dotenv(override=True)
    if not os.environ.get("GROQ_API_KEY"):
        print("Error: GROQ_API_KEY is missing in your .env file.")
        return 1

    # Step 1: Load questions and initialize our winning Retriever (MMR + 0.65 threshold)
    questions = load_questions(args.questions)
    embedder = FastEmbedEmbedder()
    store = VectorStore(args.db, embedding_model=embedder.name)
    retriever = Retriever(embedder, store, k=args.k, min_score=args.min_score, use_mmr=True)
    graph = build_rag_graph(retriever)

    # Step 2: Generate live answers and build the RAGAS EvaluationDataset
    samples = build_ragas_samples(questions, graph, limit=args.limit)
    dataset = EvaluationDataset(samples=samples)

    # Step 3: Wrap Groq in LangchainLLMWrapper so RAGAS can use it as the judge
    judge_llm = LangchainLLMWrapper(ChatGroq(model=args.model, temperature=0.0))

    metrics = [
        Faithfulness(llm=judge_llm),
        LLMContextPrecisionWithoutReference(llm=judge_llm),
    ]

    print("\nRunning RAGAS evaluation (Groq judge)...")
    result = evaluate(dataset=dataset, metrics=metrics)

    print("\n--- RAGAS Results ---")
    print(result)
    print("\nPer-question breakdown:")
    print(result.to_pandas()[["user_input", "faithfulness", "llm_context_precision_without_reference"]])
    return 0


if __name__ == "__main__":
    sys.exit(main())