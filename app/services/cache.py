import os
import redis
import faiss
import numpy as np
import hashlib
from app.core.config import settings
from app.services.embeddings import get_embeddings

try:
    redis_client = redis.from_url(settings.REDIS_URL)
    redis_client.ping()  # Check if alive
    print("Connected to Redis successfully!")
    REDIS_AVAILABLE = True
except Exception as e:
    print(f"⚠️ Redis not available ({e}). Using in-memory dictionary fallback.")
    REDIS_AVAILABLE = False
    memory_cache = {}  

class SemanticCache:
    def __init__(self):
        self.index = None
        self.cache_keys = []
        self.dimension = 384
        self.threshold = settings.CACHE_THRESHOLD
        self.ttl = 3600

    def _get_cache_key(self, query):
        return f"cache:{hashlib.md5(query.encode()).hexdigest()}"

    def add(self, query, response):
        cache_key = self._get_cache_key(query)
        
        if REDIS_AVAILABLE:
            redis_client.setex(cache_key, self.ttl, response)
        else:
            memory_cache[cache_key] = response  # Fallback
        
        # FAISS index update (same for both)
        emb = get_embeddings([query])
        if self.index is None:
            self.index = faiss.IndexFlatIP(self.dimension)
        faiss.normalize_L2(emb)
        self.index.add(emb)
        self.cache_keys.append(cache_key)

    def get(self, query):
        cache_key = self._get_cache_key(query)
        
        # 1. Exact match check
        if REDIS_AVAILABLE:
            cached = redis_client.get(cache_key)
            if cached:
                print("✅ Exact Cache Hit (Redis)!")
                return cached.decode('utf-8')
        else:
            if cache_key in memory_cache:
                print("✅ Exact Cache Hit (Memory)!")
                return memory_cache[cache_key]
        
        # 2. Semantic match check (FAISS)
        if self.index is None or self.index.ntotal == 0:
            return None
        
        emb = get_embeddings([query])
        faiss.normalize_L2(emb)
        distances, indices = self.index.search(emb, 1)
        
        if distances[0][0] >= self.threshold:
            similar_key = self.cache_keys[indices[0][0]]
            if REDIS_AVAILABLE:
                cached = redis_client.get(similar_key)
                if cached:
                    print("🔍 Semantic Cache Hit (Redis)!")
                    return cached.decode('utf-8')
            else:
                if similar_key in memory_cache:
                    print("🔍 Semantic Cache Hit (Memory)!")
                    return memory_cache[similar_key]
        return None