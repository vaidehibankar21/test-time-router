from fastapi import APIRouter
from app.models.schemas import QueryRequest, RouteResponse
from app.services.classifier import ComplexityClassifier
from app.services.router import select_model
from app.services.cache import SemanticCache
from app.services.llm_client import call_gemini
import time

router = APIRouter()

# Server start hote hi yeh load ho jayenge (cache + model)
classifier = ComplexityClassifier()
cache = SemanticCache()

@router.post("/route", response_model=RouteResponse)
async def route_query(request: QueryRequest):
    query = request.query
    start_time = time.time()
    
    # 1. Cache check karo
    cached_response = cache.get(query)
    if cached_response:
        return RouteResponse(
            response=cached_response,
            source="cache",
            model="cached",
            complexity_class=-1,
            latency_ms=(time.time() - start_time) * 1000
        )
    
    # 2. Classify karo
    class_id = classifier.predict(query)
    
    # 3. Model select karo
    model_name = select_model(class_id)
    
    # 4. Gemini API call karo
    response_text = call_gemini(query, model_name)
    
    # 5. Cache mein store karo
    cache.add(query, response_text)
    
    return RouteResponse(
        response=response_text,
        source="llm",
        model=model_name,
        complexity_class=class_id,
        latency_ms=(time.time() - start_time) * 1000
    )