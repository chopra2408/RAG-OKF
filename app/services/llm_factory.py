from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from app.core.config import settings

def get_llm(
    provider: str = settings.DEFAULT_LLM_PROVIDER, 
    model: str = None, 
    temperature: float = 0.0, 
    format: str = None,
    max_tokens: int = 2048
):
    """Returns the requested LLM instance with multi-tiered fallback protection and strict token limits."""
    
    ollama_kwargs = {"format": "json"} if format == "json" else {}
    if max_tokens:
        ollama_kwargs["num_predict"] = max_tokens

    groq_kwargs = {"model_kwargs": {"response_format": {"type": "json_object"}}} if format == "json" else {}
    if max_tokens:
        groq_kwargs["max_tokens"] = max_tokens

    # Build tiered fallbacks (Cloud Gemini Flash -> Local Ollama)
    fallbacks = []
    if settings.GEMINI_API_KEY:
        fallbacks.append(ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            google_api_key=settings.GEMINI_API_KEY, 
            temperature=temperature,
            max_output_tokens=max_tokens
        ))
    fallbacks.append(ChatOllama(model="llama3.2:3b", temperature=temperature, **ollama_kwargs))
    
    if provider == "groq":
        model_name = model or "openai/gpt-oss-20b"
        primary_llm = ChatGroq(
            api_key=settings.GROQ_API_KEY, 
            model_name=model_name, 
            temperature=temperature, 
            **groq_kwargs
        )
        return primary_llm.with_fallbacks(fallbacks) if fallbacks else primary_llm
        
    elif provider == "gemini":
        model_name = model or "gemini-2.5-flash"
        primary_llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=settings.GEMINI_API_KEY,
            temperature=temperature,
            max_output_tokens=max_tokens
        )
        gemini_fallbacks = [
            ChatGroq(api_key=settings.GROQ_API_KEY, model_name="openai/gpt-oss-20b", temperature=temperature, **groq_kwargs),
            ChatOllama(model="llama3.2:3b", temperature=temperature, **ollama_kwargs)
        ]
        return primary_llm.with_fallbacks(gemini_fallbacks)

    elif provider == "openrouter":
        model_name = model or "google/gemma-4-31b-it:free"
        primary_llm = ChatOpenAI(
            openai_api_key=settings.OPENROUTER_API_KEY, 
            openai_api_base="https://openrouter.ai/api/v1",
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens
        )
        return primary_llm.with_fallbacks(fallbacks) if fallbacks else primary_llm
        
    elif provider == "ollama":
        model_name = model or "llama3.2:3b"
        primary_llm = ChatOllama(model=model_name, temperature=temperature, **ollama_kwargs)
        # Fallback to Groq or Gemini if local Ollama has issues
        cloud_fallbacks = []
        if settings.GROQ_API_KEY:
            cloud_fallbacks.append(ChatGroq(api_key=settings.GROQ_API_KEY, model_name="openai/gpt-oss-20b", temperature=temperature, **groq_kwargs))
        if settings.GEMINI_API_KEY:
            cloud_fallbacks.append(ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=settings.GEMINI_API_KEY, temperature=temperature, max_output_tokens=max_tokens))
        return primary_llm.with_fallbacks(cloud_fallbacks) if cloud_fallbacks else primary_llm
        
    raise ValueError(f"Unsupported LLM provider: {provider}")

def get_vision_llm():
    """Returns a Vision-capable LLM for image understanding."""
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", 
        google_api_key=settings.GEMINI_API_KEY,
        temperature=0.0
    )