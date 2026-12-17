from pydantic import BaseModel, Field

from app.core.config import settings


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=settings.MAX_QUERY_LENGTH)


class RouteResponse(BaseModel):
    response: str
    source: str  # "cache" | "llm"
    model: str
    complexity_class: int
    latency_ms: float