"""Offline tests for Redis and In-Memory caching (zero Docker/Redis required)."""

import fnmatch
import time
from redis.exceptions import RedisError

from src.infra.cache import InMemoryAnswerCache, RedisAnswerCache, make_cache_key


class FakeRedisClient:
    """In-memory mock of redis-py for fast unit tests."""

    def __init__(self, fail=False):
        self.data = {}
        self.ttls = {}
        self.fail = fail

    def get(self, key):
        if self.fail:
            raise RedisError("Connection refused")
        return self.data.get(key)

    def set(self, key, value, ex=None):
        if self.fail:
            raise RedisError("Connection refused")
        self.data[key] = value
        self.ttls[key] = ex

    def scan_iter(self, match="*"):
        if self.fail:
            raise RedisError("Connection refused")
        for k in list(self.data.keys()):
            if fnmatch.fnmatch(k, match):
                yield k

    def delete(self, *keys):
        removed = 0
        for k in keys:
            if k in self.data:
                del self.data[k]
                removed += 1
        return removed


def test_make_cache_key_normalizes_and_isolates_tenants():
    k1 = make_cache_key("repo_1", "  How does Auth work? ")
    k2 = make_cache_key("repo_1", "how does auth work?")
    k3 = make_cache_key("repo_2", "how does auth work?")

    assert k1 == k2          # Same repo + same question = same key
    assert k1 != k3          # Different repo = isolated key!


def test_in_memory_cache_ttl_and_repo_invalidation():
    cache = InMemoryAnswerCache(ttl=1)
    cache.set("repo_1", "q1", {"answer": "A1"})
    cache.set("repo_2", "q1", {"answer": "A2"})

    assert cache.get("repo_1", "q1") == {"answer": "A1"}
    assert cache.invalidate_repo("repo_1") == 1
    assert cache.get("repo_1", "q1") is None
    assert cache.get("repo_2", "q1") == {"answer": "A2"}  # repo_2 unaffected!

    cache.set("repo_1", "short", {"answer": "temp"}, ttl=0.05)
    time.sleep(0.08)
    assert cache.get("repo_1", "short") is None  # Expired cleanly


def test_redis_cache_sets_ttl_and_invalidates_only_target_repo():
    fake = FakeRedisClient()
    cache = RedisAnswerCache("redis://unused", ttl=300, client=fake)

    cache.set("repo_101", "What is this?", {"answer": "A"})
    cache.set("repo_202", "What is this?", {"answer": "B"})

    assert cache.get("repo_101", "What is this?") == {"answer": "A"}
    assert all(t == 300 for t in fake.ttls.values())

    deleted = cache.invalidate_repo("repo_101")
    assert deleted == 1
    assert cache.get("repo_101", "What is this?") is None
    assert cache.get("repo_202", "What is this?") == {"answer": "B"}


def test_redis_cache_fails_gracefully_when_redis_is_down():
    broken = FakeRedisClient(fail=True)
    cache = RedisAnswerCache("redis://unused", client=broken)

    # Crash hone ke bajaye clean None / 0 return hona chahiye
    assert cache.get("repo_101", "q") is None
    cache.set("repo_101", "q", {"answer": "x"})
    assert cache.invalidate_repo("repo_101") == 0