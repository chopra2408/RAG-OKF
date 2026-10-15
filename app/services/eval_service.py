import re
import math
import time
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import JsonOutputParser
from app.services.llm_factory import get_llm

# ========================================================
# 1. ALGORITHMIC EVALUATION ENGINE (ZERO API CALLS, LOCAL)
# ========================================================

def compute_factual_grounding(answer: str, context: str) -> float:
    """
    Algorithmic hallucination detection.
    Extracts factual signals (numbers, dates, percentages, capitalized entities, technical terms)
    from the generated answer and checks what percentage is grounded in the retrieved context.
    Returns a score between 0.0 (high hallucination) and 1.0 (fully grounded).
    """
    if not answer or not answer.strip():
        return 1.0
        
    if not context or not context.strip():
        # If no context was provided (e.g. chit-chat), grounding is not applicable
        return 1.0

    context_lower = context.lower()
    
    # 1. Extract numerical tokens (integers, floats, percentages, currencies)
    numbers = set(re.findall(r'\b(?:\$|€|£)?\d+(?:[.,]\d+)?%?\b', answer))
    
    # 2. Extract technical terms / identifiers (snake_case, CamelCase, hyphenated)
    tech_terms = set(re.findall(r'\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b|\b[a-z]+[A-Z][a-zA-Z0-9]+\b', answer))
    
    # 3. Extract capitalized candidate entities (excluding first words of sentences)
    # Match words capitalized that do NOT follow a period/start of text
    candidate_entities = set(re.findall(r'(?<!\.\s)(?<!^\b)[A-Z][a-z]{2,}\b', answer))
    
    # Common stop-words that might be capitalized
    common_words = {"The", "This", "That", "These", "Those", "There", "Here", "What", "When", "Where", "Which", "Why", "How", "Also", "Then", "However", "Therefore", "Source", "Page"}
    candidate_entities = candidate_entities - common_words
    
    factual_tokens = numbers | tech_terms | candidate_entities
    
    if not factual_tokens:
        # If there are no concrete factual tokens, answer is conversational/synthesizing
        return 1.0
        
    matched_count = 0
    for token in factual_tokens:
        t_clean = token.strip().lower()
        if t_clean in context_lower:
            matched_count += 1
            
    score = matched_count / len(factual_tokens)
    return round(min(1.0, max(0.0, score)), 3)

def compute_retrieval_confidence(reranker_scores: Optional[List[float]]) -> float:
    """
    Calculates mathematical retrieval confidence from cross-encoder logits.
    Uses sigmoid normalization: 1 / (1 + exp(-score)).
    """
    if not reranker_scores:
        # No documents retrieved or pure SQL query
        return 1.0
        
    # ms-marco-MiniLM-L-6-v2 outputs logits where > 0 is relevant, > 3 is extremely high
    probabilities = []
    for s in reranker_scores:
        try:
            prob = 1.0 / (1.0 + math.exp(-float(s)))
            probabilities.append(prob)
        except OverflowError:
            probabilities.append(1.0 if s > 0 else 0.0)
            
    if not probabilities:
        return 1.0
        
    avg_conf = sum(probabilities) / len(probabilities)
    return round(min(1.0, max(0.0, avg_conf)), 3)

def compute_algorithmic_eval(
    query: str, 
    context: str, 
    answer: str, 
    reranker_scores: Optional[List[float]] = None,
    tool_success: bool = True
) -> Dict[str, Any]:
    """
    Computes deterministic, algorithmic metrics for every query in <10ms with $0 API cost.
    """
    start_time = time.time()
    
    retrieval_conf = compute_retrieval_confidence(reranker_scores)
    grounding = compute_factual_grounding(answer, context)
    tool_score = 1.0 if tool_success else 0.0
    
    # Composite Quality Score (1.0 - 10.0 scale)
    # Weights: 40% Grounding (No Hallucination) + 35% Retrieval + 25% Tool Integrity
    composite = (grounding * 0.40 + retrieval_conf * 0.35 + tool_score * 0.25) * 10.0
    composite = round(min(10.0, max(1.0, composite)), 1)
    
    # Assess hallucination risk
    if grounding >= 0.80:
        hallucination_risk = "LOW (Well Grounded)"
    elif grounding >= 0.50:
        hallucination_risk = "MODERATE"
    else:
        hallucination_risk = "HIGH (Potential Hallucination)"
        
    eval_latency_ms = round((time.time() - start_time) * 1000, 2)
    
    return {
        "retrieval_confidence": retrieval_conf,
        "factual_grounding": grounding,
        "tool_integrity": tool_score,
        "composite_score": composite,
        "hallucination_risk": hallucination_risk,
        "eval_latency_ms": eval_latency_ms,
        "eval_type": "algorithmic_deterministic"
    }

# ========================================================
# 2. TIER-2 LLM-AS-A-JUDGE (GEMINI 2.5 FLASH)
# ========================================================

class EvalScores(BaseModel):
    faithfulness: int = Field(description="Score 1-10 on whether the answer is faithful to the context (no hallucinations).")
    answer_relevance: int = Field(description="Score 1-10 on whether the answer directly answers the query.")
    context_precision: int = Field(description="Score 1-10 on whether the context contains the exact info needed.")
    reasoning: str = Field(description="Brief explanation of the scores.")

def evaluate_rag_response(query: str, context: str, answer: str) -> dict:
    """Uses Gemini Flash as a deep judge to evaluate RAG responses on-demand or for sampling."""
    print("\n========================================================")
    print(f"[EVAL-SERVICE] [TIER-2] Running Deep Evaluation via Gemini 2.5 Flash")
    print(f"========================================================\n")
    
    start_time = time.time()
    
    try:
        eval_llm = get_llm(provider="gemini", model="gemini-2.5-flash", max_tokens=512)
    except Exception as e:
        print(f"[EVAL-SERVICE] Falling back to default Groq due to error: {e}")
        eval_llm = get_llm(provider="groq", max_tokens=512)
        
    parser = JsonOutputParser(pydantic_object=EvalScores)
    
    prompt = f"""
You are an expert impartial judge evaluating a Retrieval-Augmented Generation (RAG) system.
Please evaluate the following interaction based on three criteria on a scale of 1-10:
1. Faithfulness: Does the answer strictly adhere to the facts in the context?
2. Answer Relevance: Does the answer directly address the user's query without fluff?
3. Context Precision: Did the retrieved context contain the right information to answer the query?

You MUST output your response in valid JSON matching this schema:
{parser.get_format_instructions()}

USER QUERY: {query}
RETRIEVED CONTEXT: {context}
SYSTEM ANSWER: {answer}
"""
    
    try:
        chain = eval_llm | parser
        scores = chain.invoke([HumanMessage(content=prompt)])
    except Exception as e:
        print(f"[EVAL-SERVICE] Tier-2 LLM Evaluation failed: {e}")
        scores = {
            "faithfulness": 0,
            "answer_relevance": 0,
            "context_precision": 0,
            "reasoning": f"Evaluation failed: {e}"
        }
        
    latency_ms = round((time.time() - start_time) * 1000, 2)
    return {
        "scores": scores,
        "eval_latency_ms": latency_ms,
        "evaluator_model": "gemini-2.5-flash"
    }
