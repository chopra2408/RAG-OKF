from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.api.routes import router
from app.core.db import init_db

# Run this before the FastAPI app starts
init_db()

app = FastAPI(title="Multimodal RAG System API")

# Serve the uploaded PDFs so the frontend can display a preview
app.mount("/static", StaticFiles(directory="uploads"), name="static")

# Include our API routes
app.include_router(router, prefix="/api/v1")

@app.get("/health")
def health_check():
    return {"status": "ok"}