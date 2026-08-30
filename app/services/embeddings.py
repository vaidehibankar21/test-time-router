
from sentence_transformers import SentenceTransformer

from app.core.config import settings

model = SentenceTransformer(settings.EMBEDDING_MODEL)

def get_embeddings(texts):
    if isinstance(texts, str):
        texts = [texts]


    return model.encode(texts)