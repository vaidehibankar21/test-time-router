import os

from dotenv import load_dotenv
load_dotenv()

class Settings:

    DATA_RAW_DIR: str = "data/raw"

    INDEX_SIT: str = "data/indexes/faiss_index"

    MODEL_PATH: str = "models/classifier/final"

    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    CACHE_THRESHOLD: float = 0.92

    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost: 6379")

    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")


settings = Settings()