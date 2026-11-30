# Developer Knowledge & Codebase Assistant

A local retrieval-augmented generation (RAG) application for searching software documentation and source code. It indexes a repository into a persistent Chroma database, retrieves relevant chunks with source locations, and can pass that evidence to Groq for a cited natural-language answer.

## What it does

- Discovers `.java`, `.py`, `.md`, `.txt`, `.yml`, and `.yaml` files while skipping common generated folders, symlinks, and secret-like filenames.
- Loads readable UTF-8 text files, skipping files larger than 1 MB, files containing null bytes, and files that cannot be decoded as UTF-8.
- Splits files into line-based chunks (1,000-character limit and two-line overlap by default), preferring blank-line boundaries and retaining inclusive source line numbers.
- Embeds chunks locally with FastEmbed (`BAAI/bge-small-en-v1.5` by default) and stores vectors, text, and metadata in Chroma.
- Retrieves a wider vector candidate pool, reranks candidates with exact query-term overlap, and filters weak matches using a configurable cosine-similarity threshold.
- Supports optional MMR selection for result diversity, BM25 sparse retrieval fused with vector results using reciprocal rank fusion (RRF), and Groq-powered multi-query search with RRF.
- Optionally sends retrieved context to Groq to generate an answer with citations to numbered evidence blocks.
- Offers an optional LangGraph corrective RAG (CRAG) workflow that rewrites and retries a search when the first retrieval returns no chunks above the threshold, then refuses if retries are exhausted.

The project includes an end-to-end RAG pipeline, several optional retrieval strategies, and an evaluation runner for comparing retrieval quality. See the [learning audit](docs/learning-audit.md) for implementation reasoning and recorded experiments.

Filename filtering is a safety measure, not a general secret scanner: sensitive content in an ordinary supported file may still be indexed. Review the repository and discovery rules before indexing it.

## Setup

Use Python 3 and install the project dependencies in a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

The default FastEmbed model is downloaded the first time it is used (about 100-150 MB) and cached locally. Later runs can use the cached model offline. For the answer-generation command, install the optional Groq client and configure an API key:

```bash
python -m pip install groq
```

Set `GROQ_API_KEY` in your environment or create a project-root `.env` file containing:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

Do not commit `.env` or other secrets. The indexer excludes `.env` files, but you should still keep credentials out of source control.

## Index a repository

Index a repository and optionally print the top matching chunks:

```bash
python -m src.ingestion.indexer path/to/repository --db chroma_db --query "How does authentication work?" --k 3
```

On Windows PowerShell:

```powershell
python -m src.ingestion.indexer "C:\path\to\repository" --db chroma_db --query "How does authentication work?" --k 3
```

By default, indexing rebuilds the selected database contents from the repository, removing chunks for changed or deleted files. To search an existing database without re-indexing, use `--no-index`:

```bash
python -m src.ingestion.indexer path/to/repository --db chroma_db --no-index --query "password reset" --k 5
```

The `repo` argument remains required with `--no-index`, though it is not read. The indexer and search commands must use the same embedding model. The database is stored in the selected local folder (`chroma_db` by default).

For a quick pipeline demo without downloading a model, use the deterministic word-hashing embedder:

```bash
python -m src.ingestion.indexer path/to/repository --db demo_db --demo-embedder --query "reset a user password"
```

Hashing vectors are lexical, not semantic. When searching an existing index, use `--demo-embedder` only if that index was also built with it.

## Retrieve evidence

The retrieval CLI shows the candidate scores, source locations, and which chunks pass the similarity threshold. This is useful for checking whether the default threshold (0.65) suits your repository:

```bash
python -m src.retrieval.retriever "How does authentication work?" --db chroma_db --k 5 --min-score 0.65
```

For a hashing-embedder index, add `--demo-embedder`. The threshold is a starting point and depends on the model and data; inspect real scores and adjust it as needed.

## Evaluate retrieval

The evaluation runner compares retrieved chunks with expected repository files. Its question file must contain a non-empty `questions` array. Each entry needs an `id`, a non-empty `question`, and an `expected_files` array of repository-relative paths. An empty `expected_files` array marks a question as unanswerable; `category` is optional. See [the sample question set](evaluation/questions_intelligent_db_query_agent.json).

Run an evaluation against an index built from the repository that the questions describe:

```bash
python -m src.evaluation.runner evaluation/questions_intelligent_db_query_agent.json --db chroma_db --k 5 --min-score 0.65 --output results.json
```

The report includes hit rate at 1, 3, and k, mean reciprocal rank (MRR), precision at k, refusal accuracy for unanswerable questions, and a threshold sweep. `--output` saves the summary, sweep, per-question verdicts, expected paths, and top retrieved paths as JSON. To evaluate a hashing-embedder index, add `--demo-embedder`; the embedder must match the one used to build the index. Results depend on the indexed repository and question set, so compare runs using the same inputs.

Optional retrieval modes can be compared with `--mmr`, `--hybrid`, and `--multi-query`; `--mmr-lambda` adjusts MMR's relevance/diversity balance. Multi-query mode uses Groq to generate alternate search phrasings, so it needs `GROQ_API_KEY`. For example:

```bash
python -m src.evaluation.runner evaluation/questions_intelligent_db_query_agent.json --db chroma_db --k 5 --min-score 0.65 --hybrid --mmr --output results/hybrid_mmr.json
```

[`evaluation/results/baseline.json`](evaluation/results/baseline.json) is a saved evaluation report. Its summary records 18 questions (14 answerable and 4 unanswerable). Treat it as a calibration example for that specific index and question set, not a general performance guarantee.

Compare saved evaluation reports with:

```bash
python -m src.evaluation.compare evaluation/results/baseline.json evaluation/results/path_header.json
```

The comparison shows metric changes and per-question status changes. Compare runs made with the same repository, question set, and evaluation settings.

## Learning roadmap

The project currently covers these topics:

- Document loading, line-based chunking, and source metadata
- Local embeddings and persistent vector storage
- Dense similarity retrieval, a score threshold, and lightweight lexical reranking
- MMR for balancing relevance and result diversity
- BM25 sparse retrieval, dense/sparse RRF fusion, and multi-query RAG Fusion
- Evidence-grounded answer generation and an optional LangGraph corrective retrieval loop
- Retrieval metrics, threshold sweeps, and saved evaluation reports

Use the evaluation question set to compare retrieval modes under the same index, questions, `k`, and threshold. Multi-query results also depend on generated query quality and require Groq API access. The [learning audit](docs/learning-audit.md) records implementation notes and caveats for saved comparisons.

## Ask a question

After indexing with the default FastEmbed model, ask a question using the configured Groq API key:

```bash
python ask.py "How does authentication work?"
```

`ask.py` reads the default `chroma_db` database and uses the default model and retrieval settings. It expects the database to exist and contain chunks. The generated response is instructed to answer from retrieved evidence and cite evidence block numbers; verify citations against the displayed source paths and line ranges when accuracy matters.

Enable optional retrieval modes or the corrective retrieval agent with:

```bash
python ask.py "How does authentication work?" --hybrid --mmr
python ask.py "Where is graph state defined?" --agent --max-retries 2
```

The `--agent` mode uses Groq to rewrite a search query only after a retrieval attempt returns no chunks above the threshold. It answers the original question using evidence from the successful retrieval, or returns a refusal after the retry limit. `--hybrid` enables BM25 plus vector search; `--mmr` enables diverse chunk selection. These options can be combined.

## Use the pipeline from Python

```python
from src.ingestion.embedder import FastEmbedEmbedder
from src.ingestion.indexer import index_repository
from src.ingestion.vector_store import VectorStore
from src.retrieval.retriever import Retriever, format_context

embedder = FastEmbedEmbedder()
store = VectorStore("chroma_db", embedding_model=embedder.name)
index_repository("path/to/repository", embedder, store)

result = Retriever(embedder, store).retrieve("How does authentication work?")
if result.found:
    print(format_context(result))
else:
    print("No chunks passed the relevance threshold.")
```

## Project layout

```text
ask.py                       Retrieve evidence and generate an answer with Groq
src/ingestion/
  file_discovery.py          Find eligible repository files
  loader.py                  Read eligible text files safely
  chunker.py                 Create line-based chunks with citation metadata
  embedder.py                FastEmbed and hashing embedding implementations
  vector_store.py            Persistent Chroma storage and similarity search
  indexer.py                 CLI and end-to-end indexing pipeline
src/retrieval/
  retriever.py               Dense, MMR, hybrid, and multi-query retrieval
  bm25.py                    In-memory sparse keyword index
  multi_query.py             Groq query expansion for RAG Fusion
  generator.py               Groq-based answer generation
src/agent/
  rag_graph.py               LangGraph corrective retrieval and refusal flow
tests/                       Unit and integration tests
src/evaluation/              Retrieval metrics and question-set evaluation CLI
evaluation/                  Sample evaluation questions and saved reports under results/
docs/                        Architecture, chunking, and RAG design notes
```

## Tests

Run the test suite with:

```bash
pytest
```

Tests use temporary repositories and the hashing embedder, so they do not need the FastEmbed model download or Groq API access.

## Design notes

- [Architecture](docs/module-1-architecture.md)
- [Chunking](docs/module-2-chunking.md)
- [RAG implementation reference](docs/Rag_implementation.md)
- [Learning and code change audit](docs/learning-audit.md)

The current pipeline uses full index rebuilds rather than incremental updates. The BM25 index is built in memory when hybrid retrieval starts, and the tokenizer is intentionally lightweight. Structure-aware chunking, persisted sparse indexes, and deployment remain possible future improvements.
