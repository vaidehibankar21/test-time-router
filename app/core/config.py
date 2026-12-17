import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    DATA_RAW_DIR: str = "data/raw"
    INDEX_DIR: str = "data/indexes/faiss_index"
    MODEL_PATH: str = "models/classifier/final"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    CACHE_THRESHOLD: float = 0.92
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    MAX_QUERY_LENGTH: int = 2000

    def validate(self):
        if not self.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is missing. Set it in .env")
        if not os.path.isdir(self.MODEL_PATH):
            raise RuntimeError(
                f"Classifier not found at {self.MODEL_PATH}. "
                f"Run scripts/fine_tune_bert.py first."
            )


settings = Settings()