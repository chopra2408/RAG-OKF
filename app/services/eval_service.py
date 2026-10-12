from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import JsonOutputParser
from app.services.llm_factory import get_llm
import time

class EvalScores(BaseModel):
    faithfulness: int = Field(description="Score 1-10 on whether the answer is faithful to the context (no hallucinations).")
    answer_relevance: int = Field(description="Score 1-10 on whether the answer directly answers the query.")
    context_precision: int = Field(description="Score 1-10 on whether the context contains the exact info needed.")
    reasoning: str = Field(description="Brief explanation of the scores.")

def evaluate_rag_response(query: str, context: str, answer: str) -> dict:
    """Uses Gemini Flash as a judge to evaluate RAG responses."""
    print("\n========================================================")
    print(f"[EVAL-SERVICE] Running Evaluation via Gemini 2.5 Flash")
    print(f"========================================================\n")
    
    start_time = time.time()
    
    # We enforce Gemini for evaluations since it's the best judge and covered by the user's free tier
    try:
        eval_llm = get_llm(provider="gemini", model="gemini-2.5-flash")
    except Exception as e:
        print(f"[EVAL-SERVICE] Falling back to default Groq due to error: {e}")
        eval_llm = get_llm(provider="groq")
        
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
        print(f"[EVAL-SERVICE] Evaluation failed: {e}")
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
