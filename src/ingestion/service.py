"""Reusable repository ingestion service for multi-tenant ChromaDB collections."""

from collections import Counter
from dataclasses import dataclass
import re
import subprocess
import tempfile
from pathlib import Path

from src.ingestion.chunker import chunk_repository
from src.ingestion.vector_store import DEFAULT_COLLECTION_NAME

OVERVIEW_FILE_PATH = "__REPO_OVERVIEW__.md"
_MAX_TREE_PATHS = 200

_ENTRYPOINT_SUFFIXES = (
    "application.java",
    "main.java",
    "main.py",
    "app.py",
    "server.py",
    "manage.py",
    "index.ts",
    "index.tsx",
    "main.ts",
    "main.tsx",
    "server.js",
    "index.js",
    "app.js",
    "main.go",
    "program.cs",
)

_CONFIG_FILENAMES = {
    "readme.md",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "package.json",
    "requirements.txt",
    "pyproject.toml",
    "dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "application.properties",
    "application.yml",
    "application.yaml",
}


@dataclass(frozen=True)
class _OverviewChunk:
    """Lightweight chunk matching VectorStore.add_chunks() contract."""

    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    file_type: str
    text: str


def sanitize_collection_name(repo_id: str) -> str:
    """Kisi bhi repo_id ko ChromaDB ke strict naming rules (3-63 chars) ke hisaab se safe banata hai."""
    raw = (repo_id or "").strip()
    if not raw or raw in ("default", DEFAULT_COLLECTION_NAME):
        return DEFAULT_COLLECTION_NAME

    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", raw).strip("_-")
    if len(cleaned) < 3:
        cleaned = f"repo_{cleaned}" if cleaned else "repo_default"

    cleaned = cleaned[:63].rstrip("_-")
    if len(cleaned) < 3 or not cleaned[0].isalnum():
        cleaned = f"r_{cleaned}"[:63].rstrip("_-")
    return cleaned


def _build_overview_chunk(chunks) -> _OverviewChunk:
    """Indexed files se ek structural overview chunk banata hai (summary/architecture/entry-point queries ke liye)."""
    unique_paths = sorted({c.file_path for c in chunks})
    type_counts = Counter()
    seen_files = set()
    for c in chunks:
        if c.file_path not in seen_files:
            seen_files.add(c.file_path)
            type_counts[c.file_type] += 1

    entrypoints = [
        p for p in unique_paths
        if Path(p).name.lower().endswith(_ENTRYPOINT_SUFFIXES)
    ]
    configs = [
        p for p in unique_paths
        if Path(p).name.lower() in _CONFIG_FILENAMES
    ]

    type_summary = ", ".join(f"{ftype} ({count})" for ftype, count in type_counts.most_common())
    lines = [
        "Repository Overview & Project Structure Summary",
        f"Total indexed source files: {len(unique_paths)}",
        f"File types: {type_summary}",
    ]
    if entrypoints:
        lines.append(f"Likely entry-point files: {', '.join(entrypoints[:15])}")
    if configs:
        lines.append(f"Configuration & documentation files: {', '.join(configs[:15])}")

    lines.append("")
    lines.append("Indexed File Tree:")
    for path in unique_paths[:_MAX_TREE_PATHS]:
        lines.append(f"- {path}")
    if len(unique_paths) > _MAX_TREE_PATHS:
        lines.append(f"... and {len(unique_paths) - _MAX_TREE_PATHS} more files")

    overview_text = "\n".join(lines)
    return _OverviewChunk(
        chunk_id="__repo_overview__::0",
        file_path=OVERVIEW_FILE_PATH,
        start_line=1,
        end_line=len(lines),
        file_type="overview",
        text=overview_text,
    )


def ingest_repository(repo_path: str | Path, store, embedder) -> dict:
    """Local folder ke code files ko chunk aur embed karke isolated Chroma collection mein save karta hai."""
    chunks = chunk_repository(repo_path)
    if not chunks:
        raise ValueError("No supported source files found in the repository.")

    unique_files = len({c.file_path for c in chunks})
    overview_chunk = _build_overview_chunk(chunks)
    all_chunks = [overview_chunk, *chunks]

    # File path header ke saath embed karne se retrieval accuracy better milti hai
    texts_to_embed = [
        f"# File: {overview_chunk.file_path} (Repository summary, project architecture, entry point, file structure)\n\n{overview_chunk.text}",
        *[f"# File: {c.file_path}\n\n{c.text}" for c in chunks],
    ]
    embeddings = embedder.embed_documents(texts_to_embed)

    # Purane chunks saaf karo taaki deleted files ka kachra na rahe
    store.clear()
    store.add_chunks(all_chunks, embeddings)

    return {"files_indexed": unique_files, "chunks_indexed": len(all_chunks)}


def ingest_github_url(repo_url: str, store, embedder) -> dict:
    """Public Git repo ko temp folder mein shallow-clone karke ingest karta hai aur temp folder delete kar deta hai."""
    url = repo_url.strip()
    allowed_prefixes = ("https://github.com/", "https://gitlab.com/", "https://bitbucket.org/")
    if not url.startswith(allowed_prefixes):
        raise ValueError("Only public HTTPS GitHub, GitLab, or Bitbucket URLs are allowed.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", url, tmp_dir],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or "git clone failed").strip()
            raise RuntimeError(f"Failed to clone repository: {err}") from exc

        return ingest_repository(tmp_dir, store, embedder)