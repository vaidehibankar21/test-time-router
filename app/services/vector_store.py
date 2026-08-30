import faiss

import numpy as np

import pickle
import os
from app.core.config import settings
from app.services.embeddings import get_embeddings

class FAISSVectorStore:
    def __init__(self):
        self.index = None
        self.chunks = []
        self.dimension = 384

    def build_index(self, chunks):
        self.chunks = chunks
        embeddings = get_embeddings(chunks)

        self.index = faiss.IndexFlatL2(self.dimension)

        self.index.add(np.array(embeddings, dtype = np.float32))
        print(f"Index built with {len(chunks)} chunks")

    def save(self):

        os.makedirs(settings.INDEX_SIT, exist_ok=True)

        faiss.write_index(self.index, f"{settings.INDEX_SIT}/index.faiss")

        with open(f"{settings.INDEX_SIT}/chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

        print("Index saved to disk")

    def load(self):
        self.index = faiss.read_index(f"{settings.INDEX_SIT}/index.faiss")

        with open(f"{settings.INDEX_SIT}/chunks.pkl", "rb") as f:
            self.chunks = pickle.laod(f)

        print("Index loaded from disk")

    def search(self, query, k = 2):
        query_emb = get_embeddings([query])

        distances, indices = self.index.search(np.array(query_emb, dtype = np.float32), k)

        results = [self.chunks[i] for i  in indices[0]]
        return results