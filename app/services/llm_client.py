import random
import time

from google import genai

from app.core.config import settings


_client = None


def _get_client() -> "genai.Client":
    global _client
    if _client is None:
        if not settings.GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to your .env file."
            )
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client


def _resolve_model(model_name: str) -> str:

    return "gemini-2.5-flash"


def call_gemini(query: str, model_name: str, max_retries: int = 6) -> str:
    client = _get_client()
    model = _resolve_model(model_name)

    last_error = None
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=query,
            )
            if response and getattr(response, "text", None):
                return response.text
            raise RuntimeError("Gemini returned an empty response.")
        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                wait = (2 ** attempt) + random.uniform(0.5, 1.5)
                print(
                    f"Gemini attempt {attempt + 1}/{max_retries} failed: {e}. "
                    f"Retrying in {wait:.1f}s..."
                )
                time.sleep(wait)

    raise RuntimeError(
        f"Gemini call failed after {max_retries} attempts: {last_error}"
    )