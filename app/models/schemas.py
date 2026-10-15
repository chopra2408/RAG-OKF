from pydantic import BaseModel, Field
from typing import List, Optional, Union, Dict, Any

# --- CHAT REQUEST WITH TOKEN CAP & OPTIONAL DEEP EVAL ---
class ChatRequest(BaseModel):
    query: str = Field(..., max_length=4000, description="User query (capped at 4,000 characters to prevent token bloat)")
    thread_id: str        # <--- REQUIRED
    user_id: str          # <--- REQUIRED (To fetch long-term smart memory)
    system_prompt: Optional[str] = "You are a helpful assistant."
    use_rag: bool = False
    use_okf: bool = False
    rag_version: Optional[str] = "v8" 
    llm_provider: Optional[str] = "groq"
    decision_provider: Optional[str] = "ollama"
    decision_model: Optional[str] = "llama3.2:3b"
    document_name: Optional[Union[str, List[str]]] = None
    run_eval: Optional[bool] = False  # <--- Optional flag to trigger Tier-2 Gemini Flash judge

# --- OKF SCHEMAS ---
class OKFTriple(BaseModel):
    subject: str = Field(description="The main entity (e.g., 'Pablo Neruda', 'Company X')")
    predicate: str = Field(description="The relationship (e.g., 'ate', 'acquired', 'is located in')")
    object: str = Field(description="The target entity or value (e.g., 'Lobster', 'Startup Y', 'London')")

class OKFExtraction(BaseModel):
    triples: List[OKFTriple] = Field(description="List of factual triples extracted from the text.")
    
class UserCreate(BaseModel):
    username: str

class ThreadCreate(BaseModel):
    user_id: str
    title: str = "New Chat"

# --- TOKEN & ALGORITHMIC EVALUATION METRICS SCHEMAS ---
class TokenMetrics(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    context_tokens: int = 0
    context_budget_limit: int = 3500
    budget_usage_percent: float = 0.0

class AlgorithmicEval(BaseModel):
    retrieval_confidence: float = 1.0
    factual_grounding: float = 1.0
    tool_integrity: float = 1.0
    composite_score: float = 10.0
    hallucination_risk: str = "LOW (Well Grounded)"
    eval_latency_ms: float = 0.0

class ObservabilityMetrics(BaseModel):
    latency_ms: float = 0.0
    tokens: TokenMetrics = Field(default_factory=TokenMetrics)
    agents_executed: List[str] = Field(default_factory=list)
    algorithmic_eval: Optional[AlgorithmicEval] = None
    tier2_eval: Optional[Dict[str, Any]] = None

class ChatResponse(BaseModel):
    reply: str
    context: Optional[str] = None
    metrics: Optional[ObservabilityMetrics] = None
    active_memories: Optional[List[str]] = None

class EvalRequest(BaseModel):
    query: str
    context: str
    answer: str

class EvalResponse(BaseModel):
    scores: dict
    eval_latency_ms: float
    evaluator_model: str