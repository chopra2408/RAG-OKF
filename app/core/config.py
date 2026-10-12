from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Multimodal RAG and OKF API"
    
    # LLM APIs
    GROQ_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    
    # Embedding APIs
    HF_TOKEN: str = "" # HuggingFace token
    GEMINI_API_KEY: str = ""
    
    # Vector DB
    PINECONE_API_KEY: str = ""
    PINECONE_INDEX_NAME: str = "rag-production"
    
    # Defaults
    DEFAULT_LLM_PROVIDER: str = "groq"
    DEFAULT_EMBED_PROVIDER: str = "local"

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()