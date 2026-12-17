import hashlib
import threading

import faiss
import numpy as np
import redis

from app.core.config import settings
from app.services.embeddings import get_embeddings


class SemanticCache:
    def __init__(self):
        self._lock = threading.Lock()
        self.index = None
        self.cache_keys = []
        self.dimension = 384
        self.threshold = settings.CACHE_THRESHOLD
        self.ttl = 3600
        self._memory = {}
        self._redis = None
        self._try_connect_redis()

    def _try_connect_redis(self):
        try:
            client = redis.from_url(
                settings.REDIS_URL,
                socket_connect_timeout=1,
                socket_timeout=1,
                decode_responses=False,
            )
            client.ping()
            self._redis = client
            print("Connected to Redis successfully!")
        except Exception as e:
            print(f"Redis not available ({e}). Using in-memory fallback.")
            self._redis = None

    def _cache_key(self, query: str) -> str:
        return f"cache:{hashlib.md5(query.encode()).hexdigest()}"

    def _get_value(self, key: str):
        if self._redis is not None:
            try:
                v = self._redis.get(key)
                return v.decode("utf-8") if v else None
            except Exception:
                print("Redis went down. Falling back to in-memory cache.")
                self._redis = None
        return self._memory.get(key)

    def _set_value(self, key: str, value: str):
        if self._redis is not None:
            try:
                self._redis.setex(key, self.ttl, value)
                return
            except Exception:
                print("Redis went down. Falling back to in-memory cache.")
                self._redis = None
        self._memory[key] = value

    def add(self, query: str, response: str):
        key = self._cache_key(query)
        self._set_value(key, response)

        emb = get_embeddings([query])
        emb = np.asarray(emb, dtype=np.float32)
        faiss.normalize_L2(emb)

        with self._lock:
            if self.index is None:
                self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(emb)
            self.cache_keys.append(key)

    def get(self, query: str):
        key = self._cache_key(query)

        # 1. Exact match
        exact = self._get_value(key)
        if exact is not None:
            print("Exact cache hit.")
            return exact

        # 2. Semantic match
        emb = get_embeddings([query])
        emb = np.asarray(emb, dtype=np.float32)
        faiss.normalize_L2(emb)

        with self._lock:
            if self.index is None or self.index.ntotal == 0:
                return None
            distances, indices = self.index.search(emb, 1)
            if distances[0][0] < self.threshold:
                return None
            matched_key = self.cache_keys[indices[0][0]]

        value = self._get_value(matched_key)
        if value is not None:
            print(f"Semantic cache hit (score={distances[0][0]:.3f}).")
        return value