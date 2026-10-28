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
    
    # Auth & Security
    REQUIRE_API_KEY: bool = True
    DEV_API_KEY: str = "rag-dev-key-supersecret"
    JWT_SECRET_KEY: str = "rag-super-secret-jwt-key-production-change-2026"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days
    MAX_HISTORY_MESSAGES: int = 6

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()