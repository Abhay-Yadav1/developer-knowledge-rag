"""Evaluate end-to-end agent answers with RAGAS and a Groq judge.

This runner measures answer faithfulness and context precision. It uses the
LangGraph agent to create live answers, rather than reusing precomputed text.

Usage:
    python -m src.evaluation.ragas_eval "evaluation/questions_intelligent_db_query_agent.json" --limit 3

The Chroma database must already contain the repository described by the
question set, and GROQ_API_KEY must be available through the environment or
the project-root .env file.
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
    """Run the agent and convert answerable questions into RAGAS samples."""
    # Refusal behavior is covered separately by retrieval runner refusal_accuracy.
    # Limiting the sample count also keeps judge calls and API cost predictable.
    if limit < 0:
        raise ValueError("limit must be zero or greater")

    answerable = [q for q in questions if q["expected_files"]][:limit]
    samples = []

    for q in answerable:
        print(f"Running agent on {q['id']}: {q['question']}")
        state = run_agentic_rag(graph, q["question"], max_retries=1)

        # RAGAS consumes context as plain text, without file or line metadata.
        # The agent answer and each retrieved chunk text form one evaluation sample.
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
    parser.add_argument("questions", help="Path to the evaluation questions JSON file")
    parser.add_argument("--db", default="chroma_db", help="Chroma database folder (default: chroma_db)")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help=f"Chunks retrieved per question (default: {DEFAULT_K})")
    parser.add_argument("--min-score", type=float, default=0.65, help="Minimum cosine similarity used by the agent (default: 0.65)")
    # Keeping the default small makes local experiments cheap while still
    # producing enough samples to inspect the most relevant failure modes.
    parser.add_argument("--limit", type=int, default=3, help="Number of answerable questions to evaluate (default: 3)")
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="Groq model used as the RAGAS judge")
    args = parser.parse_args(argv)

    # .env values are intentionally loaded for CLI use. override=True keeps
    # evaluation behavior explicit and consistent with the other Groq entry points.
    load_dotenv(override=True)
    if not os.environ.get("GROQ_API_KEY"):
        print("Error: GROQ_API_KEY is missing. Set it in the shell or in project-root .env.")
        return 1

    if args.limit < 0:
        print("Error: --limit must be zero or greater.")
        return 1

    try:
        questions = load_questions(args.questions)

        # The MMR setting makes the agent retrieve a diverse evidence set,
        # while the threshold prevents weak matches from reaching generation.
        embedder = FastEmbedEmbedder()
        store = VectorStore(args.db, embedding_model=embedder.name)
        if store.count() == 0:
            print(f"Error: database '{args.db}' is empty. Run src.ingestion.indexer first.")
            return 1

        retriever = Retriever(embedder, store, k=args.k, min_score=args.min_score, use_mmr=True)
        graph = build_rag_graph(retriever)

        # Generate live answers before constructing the RAGAS dataset.
        samples = build_ragas_samples(questions, graph, limit=args.limit)
        if not samples:
            print("Error: no answerable questions were selected for RAGAS evaluation.")
            return 1
        dataset = EvaluationDataset(samples=samples)

        # RAGAS metrics call the Groq judge through LangChain. Temperature zero
        # keeps judge decisions as deterministic as the underlying model allows.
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
    except (ValueError, OSError) as error:
        print(f"Error: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())