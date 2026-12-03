"""Reusable repository ingestion service for multi-tenant ChromaDB collections."""

import re
import subprocess
import tempfile
from pathlib import Path

from src.ingestion.chunker import chunk_repository
from src.ingestion.vector_store import DEFAULT_COLLECTION_NAME


def sanitize_collection_name(repo_id: str) -> str:
    """Kisi bhi repo_id ko ChromaDB ke strict naming rules (3-63 chars) ke hisaab se safe banata hai."""
    raw = (repo_id or "").strip()
    if not raw or raw in ("default", DEFAULT_COLLECTION_NAME):
        return DEFAULT_COLLECTION_NAME

    # Invalid characters ko underscore se replace karo
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", raw).strip("_-")
    if len(cleaned) < 3:
        cleaned = f"repo_{cleaned}" if cleaned else "repo_default"

    cleaned = cleaned[:63].rstrip("_-")
    if len(cleaned) < 3 or not cleaned[0].isalnum():
        cleaned = f"r_{cleaned}"[:63].rstrip("_-")
    return cleaned


def ingest_repository(repo_path: str | Path, store, embedder) -> dict:
    """Local folder ke code files ko chunk aur embed karke isolated Chroma collection mein save karta hai."""
    chunks = chunk_repository(repo_path)
    if not chunks:
        raise ValueError("No supported source files found in the repository.")

    # File path header ke saath embed karne se retrieval accuracy (Hit@1 / MRR) better milti hai
    texts_to_embed = [f"# File: {c.file_path}\n\n{c.text}" for c in chunks]
    embeddings = embedder.embed_documents(texts_to_embed)

    # Purane chunks saaf karo taaki deleted files ka kachra na rahe
    store.clear()
    store.add_chunks(chunks, embeddings)

    unique_files = len({c.file_path for c in chunks})
    return {"files_indexed": unique_files, "chunks_indexed": len(chunks)}


def ingest_github_url(repo_url: str, store, embedder) -> dict:
    """Public Git repo ko temp folder mein shallow-clone karke ingest karta hai aur temp folder delete kar deta hai."""
    url = repo_url.strip()
    # Security check: sirf valid HTTPS Git hosts allow karo (local file:// paths block)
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