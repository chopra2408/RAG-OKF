from typing import Optional, List
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Multimodal RAG and OKF API"
    ENVIRONMENT: str = "development"  # "development" | "staging" | "production"
    
    # LLM APIs
    GROQ_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    
    # Embedding APIs
    HF_TOKEN: str = "" # HuggingFace token
    GEMINI_API_KEY: str = ""
    
    # Vector DB
    PINECONE_API_KEY: str = ""
    PINECONE_INDEX_NAME: str = "rag-production"
    
    # Database
    DATABASE_URL: str = "sqlite:///memory.db"
    
    # Defaults
    DEFAULT_LLM_PROVIDER: str = "groq"
    DEFAULT_EMBED_PROVIDER: str = "local"
    
    # Auth & Security
    REQUIRE_API_KEY: bool = True
    DEV_API_KEY: Optional[str] = "rag-dev-key-supersecret"
    JWT_SECRET_KEY: str = "rag-super-secret-jwt-key-production-change-2026"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days
    MAX_HISTORY_MESSAGES: int = 6

    # Upload Boundaries & Quotas
    MAX_UPLOAD_SIZE_BYTES: int = 25 * 1024 * 1024  # 25 MB max per file
    ALLOWED_EXTENSIONS: List[str] = [".pdf", ".docx", ".txt", ".csv", ".xlsx", ".png", ".jpg", ".jpeg"]

    def validate_production_secrets(self):
        """Ensures secure secrets in production environments."""
        if self.ENVIRONMENT == "production":
            if not self.JWT_SECRET_KEY or self.JWT_SECRET_KEY == "rag-super-secret-jwt-key-production-change-2026":
                raise ValueError("CRITICAL SECURITY ERROR: JWT_SECRET_KEY must be overridden with a secure secret in production!")
            if self.DEV_API_KEY:
                object.__setattr__(self, "DEV_API_KEY", None)

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
settings.validate_production_secrets()
