from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(title = "Test-Time-Router", version="1.0.0")

app.include_router(router)

@app.get('/')
async def root():
    return {"message" : "Test-Time-Router Phase 1 Complete!"}
