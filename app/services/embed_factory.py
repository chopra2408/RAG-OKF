from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.embeddings import OllamaEmbeddings
from app.core.config import settings
from langchain_huggingface import HuggingFaceEndpointEmbeddings

def get_embeddings(provider: str = settings.DEFAULT_EMBED_PROVIDER, model: str = None):
    
    if provider == "huggingface":
        model_name = model or "BAAI/bge-m3" 
        # USE the new class
        return HuggingFaceEndpointEmbeddings(
            huggingfacehub_api_token=settings.HF_TOKEN,
            model=model_name
        )

    elif provider == "gemini":
        model_name = model or "models/embedding-001"
        return GoogleGenerativeAIEmbeddings(
            google_api_key=settings.GEMINI_API_KEY,
            model=model_name
        )
        
    elif provider == "ollama":
        model_name = model or "nomic-embed-text"
        return OllamaEmbeddings(model=model_name)
        
    raise ValueError(f"Unsupported Embedding provider: {provider}")