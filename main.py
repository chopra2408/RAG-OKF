import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.api.routes import router
from app.core.db import init_db

# Run this before the FastAPI app starts
init_db()

app = FastAPI(title="Multimodal RAG System API")

from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the uploaded PDFs so the frontend can display a preview
app.mount("/static", StaticFiles(directory="uploads"), name="static")

# Include our API routes
app.include_router(router, prefix="/api/v1")

from fastapi.openapi.utils import get_openapi

def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title="Multimodal RAG System API",
        version="1.0",
        openapi_version="3.0.2",
        routes=app.routes,
    )
    # Fix the Swagger UI bug that prevents multi-file upload buttons
    for key, val in openapi_schema["components"]["schemas"].items():
        if "properties" in val and "files" in val["properties"]:
            val["properties"]["files"]["items"] = {"type": "string", "format": "binary"}
            
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

@app.get("/health")
def health_check():
    return {"status": "ok"}