from langchain_huggingface import HuggingFaceEndpointEmbeddings # The API one
from langchain_huggingface import HuggingFaceEmbeddings         # ⚡ THE LOCAL ONE ⚡
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.embeddings import OllamaEmbeddings
from app.core.config import settings

def get_embeddings(provider: str = settings.DEFAULT_EMBED_PROVIDER, model: str = None):
    
    if provider == "huggingface_api":
        # The old API method that ran out of credits
        model_name = model or "BAAI/bge-m3" 
        return HuggingFaceEndpointEmbeddings(
            huggingfacehub_api_token=settings.HF_TOKEN,
            repo_id=model_name
        )
        
    elif provider == "local":
        # ⚡ NEW: Runs 100% on your machine! ⚡
        # We must keep bge-m3 so it matches our Pinecone 1024 dimension index
        model_name = model or "BAAI/bge-m3"
        print(f"Loading LOCAL embedding model: {model_name}...")
        
        # 1. AUTO-DETECT GPU: Use cuda if available, else cpu
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {device} for local embeddings.")
        
        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': device}, 
            encode_kwargs={'normalize_embeddings': True}
        )
        
        return embeddings
        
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