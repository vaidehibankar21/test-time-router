import logging
import time
from functools import lru_cache

from fastapi import APIRouter, HTTPException

from app.models.schemas import QueryRequest, RouteResponse
from app.services.cache import SemanticCache
from app.services.classifier import ComplexityClassifier
from app.services.llm_client import call_gemini
from app.services.router import select_model

logger = logging.getLogger(__name__)

router = APIRouter()


@lru_cache(maxsize=1)
def _get_classifier() -> ComplexityClassifier:
    logger.info("Loading classifier...")
    return ComplexityClassifier()


@lru_cache(maxsize=1)
def _get_cache() -> SemanticCache:
    logger.info("Initializing semantic cache...")
    return SemanticCache()


@router.post("/route", response_model=RouteResponse)
def route_query(request: QueryRequest):  # sync so FastAPI runs it in a threadpool
    query = request.query
    start_time = time.time()

    cache = _get_cache()

    # 1. Cache check
    try:
        cached = cache.get(query)
    except Exception:
        logger.exception("Cache read failed; continuing without cache.")
        cached = None

    if cached:
        return RouteResponse(
            response=cached,
            source="cache",
            model="cached",
            complexity_class=-1,
            latency_ms=(time.time() - start_time) * 1000,
        )

    # 2. Classify
    try:
        class_id = _get_classifier().predict(query)
    except Exception:
        logger.exception("Classifier failed; defaulting to flash.")
        class_id = 0

    # 3. Route
    model_name = select_model(class_id)

    # 4. Call LLM
    try:
        response_text = call_gemini(query, model_name)
    except Exception as e:
        logger.exception("LLM call failed.")
        raise HTTPException(status_code=502, detail=f"Upstream LLM error: {e}")

    # 5. Store
    try:
        cache.add(query, response_text)
    except Exception:
        logger.exception("Cache write failed; ignoring.")

    return RouteResponse(
        response=response_text,
        source="llm",
        model=model_name,
        complexity_class=class_id,
        latency_ms=(time.time() - start_time) * 1000,
    )