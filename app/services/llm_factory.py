from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from app.core.config import settings

def get_llm(provider: str = settings.DEFAULT_LLM_PROVIDER, model: str = None, temperature: float = 0.0):
    """Returns the requested LLM instance."""
    
    if provider == "groq":
        # Default to llama3-8b for fast free generation
        model_name = model or "openai/gpt-oss-20b"
        return ChatGroq(api_key=settings.GROQ_API_KEY, model_name=model_name, temperature=temperature)
        
    elif provider == "openrouter":
        # OpenRouter uses the OpenAI SDK format
        model_name = model or "meta-llama/llama-3-8b-instruct:free"
        return ChatOpenAI(
            openai_api_key=settings.OPENROUTER_API_KEY, 
            openai_api_base="https://openrouter.ai/api/v1",
            model_name=model_name,
            temperature=temperature
        )
        
    elif provider == "ollama":
        model_name = model or "llama3"
        return ChatOllama(model=model_name, temperature=temperature)
        
    raise ValueError(f"Unsupported LLM provider: {provider}")

def get_vision_llm():
    """Returns a Vision-capable LLM for image understanding."""
    # Gemini 1.5 Flash is free, fast, and great at reading charts/diagrams
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash", 
        google_api_key=settings.GEMINI_API_KEY,
        temperature=0.0
    )