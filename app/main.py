import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.core.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(title="Test-Time-Router", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.on_event("startup")
def _startup():
    settings.validate()
    logging.getLogger(__name__).info("Config validated. Ready.")


@app.get("/")
def root():
    return {"message": "Test-Time-Router is running."}


@app.get("/health")
def health():
    return {"status": "ok"}