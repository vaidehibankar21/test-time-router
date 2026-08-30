import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.ingestion import load_and_chunk
from app.services.vector_store import FAISSVectorStore

print("Loading data...")
chunks = load_and_chunk()
print(f"Total chunks: {len(chunks)}")

store = FAISSVectorStore()
store.build_index(chunks)

store.save()

print("\n Testing Search...")
results = store.search("What is Deep Learning?", k = 1)
print(f"Result: {results[0]}")