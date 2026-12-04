"""Distributed Redis Cache with automatic In-Memory fallback.

Design Pattern: Strategy / Interface Pattern
- `RedisAnswerCache` aur `InMemoryAnswerCache` dono ke EXACT same 4 methods hain:
  get(), set(), invalidate_repo(), clear().
- Isse `app.py` ko farq nahi padta ki peeche Redis chal raha hai ya Python dict!
"""

import hashlib
import json
import os
import time
from typing import Any

import redis
from redis.exceptions import RedisError

DEFAULT_TTL_SECONDS = 300  # 5 minutes


def make_cache_key(repo_id: str, question: str) -> str:
    """Har (repo_id, question) pair ke liye ek unique, safe Redis key banata hai.

    Example:
        repo_id="repo_101", question="How does auth work?"
        -> "rag:ans:repo_101:9f86d081884c7d65"
    """
    # Normalize: extra spaces aur uppercase/lowercase ka farq khatam karo
    normalized = question.strip().lower()
    # SHA-256 hash: 1000-char ka question bhi sirf 16-char ki clean key ban jayega
    q_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
    # Colon (:) Redis ki industry convention hai namespaces banane ke liye
    return f"rag:ans:{repo_id}:{q_hash}"


class InMemoryAnswerCache:
    """Fallback cache jab Redis band ho (jaise offline pytest ke dauran)."""

    def __init__(self, ttl: int = DEFAULT_TTL_SECONDS):
        self._ttl = ttl
        # Format: { "rag:ans:repo_101:abc...": (expiry_timestamp, data_dict) }
        self._store: dict[str, tuple[float, dict[str, Any]]] = {}

    def get(self, repo_id: str, question: str) -> dict[str, Any] | None:
        key = make_cache_key(repo_id, question)
        entry = self._store.get(key)
        if not entry:
            return None

        expires_at, data = entry
        if time.time() >= expires_at:
            del self._store[key]  # TTL khatam -> delete karo aur cache miss maano
            return None
        return data

    def set(self, repo_id: str, question: str, value: dict[str, Any], ttl: int | None = None) -> None:
        key = make_cache_key(repo_id, question)
        expires_at = time.time() + (ttl or self._ttl)
        self._store[key] = (expires_at, value)

    def invalidate_repo(self, repo_id: str) -> int:
        """Sirf ek specific repo ke saare cached answers delete karta hai."""
        prefix = f"rag:ans:{repo_id}:"
        stale_keys = [k for k in self._store if k.startswith(prefix)]
        for k in stale_keys:
            del self._store[k]
        return len(stale_keys)

    def clear(self) -> None:
        self._store.clear()


class RedisAnswerCache:
    """Production Redis cache: sabhi FastAPI pods/replicas ke beech shared."""

    def __init__(self, redis_url: str, ttl: int = DEFAULT_TTL_SECONDS, client: Any = None):
        self._ttl = ttl
        if client is not None:
            # Testing ke liye fake client inject karne ka option
            self._client = client
        else:
            # decode_responses=True: Redis bytes (b'...') ki jagah seedha Python str dega
            # socket_connect_timeout=2: agar Redis down hai toh 2 sec mein fail-fast ho jao
            self._client = redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
            )
            # Startup check: confirm karo ki Redis sach mein zinda hai
            self._client.ping()

    def get(self, repo_id: str, question: str) -> dict[str, Any] | None:
        key = make_cache_key(repo_id, question)
        try:
            raw = self._client.get(key)  # O(1) lookup in RAM
            return json.loads(raw) if raw else None
        except RedisError:
            # Production Resilience: Agar Redis beech mein down ho jaye,
            # toh user ko 500 error mat do—cache miss maano aur LangGraph se jawaab le aao!
            return None

    def set(self, repo_id: str, question: str, value: dict[str, Any], ttl: int | None = None) -> None:
        key = make_cache_key(repo_id, question)
        payload = json.dumps(value)
        try:
            # ex=ttl: Redis is key par auto-expiry timer laga dega (SETEX behavior)
            self._client.set(key, payload, ex=(ttl or self._ttl))
        except RedisError:
            pass  # Cache write fail hone par request fail nahi honi chahiye

    def invalidate_repo(self, repo_id: str) -> int:
        """Repo re-ingest hone par uske saare purane cached answers safely hatata hai."""
        pattern = f"rag:ans:{repo_id}:*"
        try:
            # IMPORTANT: `KEYS *` Redis ko block kar deta hai; `scan_iter` non-blocking batches mein scan karta hai
            keys = list(self._client.scan_iter(match=pattern))
            if not keys:
                return 0
            return int(self._client.delete(*keys))
        except RedisError:
            return 0

    def clear(self) -> None:
        """Sirf hamare app ke keys (`rag:ans:*`) delete karta hai, poora Redis DB wipe nahi karta."""
        try:
            keys = list(self._client.scan_iter(match="rag:ans:*"))
            if keys:
                self._client.delete(*keys)
        except RedisError:
            pass


def create_answer_cache(redis_url: str | None = None, ttl: int = DEFAULT_TTL_SECONDS):
    """Factory: REDIS_URL set hai aur Redis chal raha hai toh Redis use karo, warna In-Memory fallback."""
    url = redis_url if redis_url is not None else os.environ.get("REDIS_URL")
    if url:
        try:
            cache = RedisAnswerCache(url, ttl=ttl)
            print(f"[Cache] Connected to Redis at {url}")
            return cache
        except RedisError as exc:
            print(f"[Cache] Redis unreachable ({exc}); falling back to InMemoryAnswerCache.")
    return InMemoryAnswerCache(ttl=ttl)