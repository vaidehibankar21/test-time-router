from pydantic import BaseModel

class QueryRequest(BaseModel):
    query: str

class RouteResponse(BaseModel):
    response: str
    source: str       # "cache" ya "llm"
    model: str
    complexity_class: int
    latency_ms: float