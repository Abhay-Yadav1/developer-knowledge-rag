"""CLI entry point: repository ke baare mein questions poochne ke liye.

Examples:
    python ask.py "How does query validation work?"
    python ask.py "How does query validation work?" --agent --mmr
    python ask.py "How do I bake a chocolate cake?" --agent --mmr
"""

import argparse
import re

from src.agent.rag_graph import build_rag_graph, run_agentic_rag
from src.ingestion.embedder import FastEmbedEmbedder
from src.ingestion.vector_store import VectorStore
from src.retrieval.generator import generate_answer
from src.retrieval.retriever import DEFAULT_K, Retriever, format_context


def _print_sources(answer, chunks):
    """Answer mein jo [1], [2] citations aaye hain, sirf unke file paths print karta hai."""
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    if cited:
        print("\nSources:")
        for n in cited:
            if 1 <= n <= len(chunks):
                c = chunks[n - 1]
                print(f"[{n}] {c.file_path} L{c.start_line}-L{c.end_line}")


def main():
    
    parser = argparse.ArgumentParser(description="Ask questions about the indexed codebase.")
    parser.add_argument("question", help="Your question about the repository")
    parser.add_argument("--db", default="chroma_db", help="ChromaDB folder (default: chroma_db)")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help=f"Chunks to retrieve (default: {DEFAULT_K})")
    # Offline Lab (runner.py) se humein 0.65 best threshold mila tha, isliye default 0.65 rakha hai
    parser.add_argument("--min-score", type=float, default=0.65, help="Minimum cosine similarity (default: 0.65)")
    parser.add_argument("--mmr", action="store_true", help="Enable MMR for diverse chunks")
    parser.add_argument("--hybrid", action="store_true", help="Enable Hybrid Search (Vectors + BM25)")
    parser.add_argument("--agent", action="store_true", help="Use LangGraph Agentic RAG (CRAG retry loop)")
    parser.add_argument("--max-retries", type=int, default=1, help="Max query rewrites in agent mode (default: 1)")
    args = parser.parse_args()

    # Step 1: Winning retrieval settings yahan configure karo (Dependency Injection)
    embedder = FastEmbedEmbedder()
    store = VectorStore(args.db, embedding_model=embedder.name)
    retriever = Retriever(
        embedder,
        store,
        k=args.k,
        min_score=args.min_score,
        use_mmr=args.mmr,
        use_hybrid=args.hybrid,
    )

    # Step 2: Mode ke hisaab se ya toh LangGraph Agent chalao, ya simple RAG
    if args.agent:
        print(f"Running Agentic RAG for: '{args.question}'...\n")
        graph = build_rag_graph(retriever)
        final_state = run_agentic_rag(graph, args.question, max_retries=args.max_retries)

        # Agent trace print karo taaki pata chale fast-path chala ya rewrite-retry chala
        print(f"[Agent status: {final_state['status']} | retries: {final_state['retry_count']}]")
        if final_state["retry_count"] > 0:
            print(f"[Rewritten query: {final_state['current_query']}]")
        print()

        print(final_state["answer"])
        _print_sources(final_state["answer"], final_state["chunks"])
    else:
        print(f"Searching for: '{args.question}'...")
        retrieval_result = retriever.retrieve(args.question)
        context = format_context(retrieval_result)
        print("Generating answer...\n")

        answer = generate_answer(args.question, context)
        print(answer)
        _print_sources(answer, retrieval_result.chunks)


if __name__ == "__main__":
    main()