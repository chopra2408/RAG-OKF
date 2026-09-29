from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from pydantic import BaseModel, Field
from app.graphs.state import AgentState
from app.services.llm_factory import get_llm

# Import our world-class retrieval and rewrite tools from V4!
from app.graphs.v4_agentic_rag import rewrite_query, multi_query_hybrid_retrieve

# ==========================================
# 1. THE GENERATOR (Now listens to feedback)
# ==========================================
def generate_answer(state: AgentState):
    print("\n[V5] Agent 3 (Generator) is drafting the answer...")
    llm = get_llm(state.get("llm_provider", "groq"))
    
    # Check if the Judge rejected a previous attempt
    feedback = state.get("feedback", "")
    feedback_prompt = f"\n\nWARNING - PREVIOUS ATTEMPT FAILED. JUDGE FEEDBACK: {feedback}\nFIX YOUR MISTAKES!" if feedback else ""
    
    full_system_prompt = f"""
    {state.get('system_prompt', 'You are a highly accurate enterprise assistant.')}
    
    RULES:
    1. Answer based ONLY on the context. Do not invent names or facts.
    2. You MUST cite sources like this: (Source: filename.pdf, Page X). Do NOT use [1] or [1†L1].
    
    CONTEXT:
    {state['context']}
    {feedback_prompt}
    """
    
    # We replace the last AI message if we are retrying, so we don't clutter history
    clean_messages = [m for m in state["messages"] if not isinstance(m, AIMessage)]
    
    messages = [SystemMessage(content=full_system_prompt)] + clean_messages
    response = llm.invoke(messages)
    
    # Increment the retry counter
    current_retries = state.get("generation_retries", 0)
    
    return {"messages": [response], "generation_retries": current_retries + 1}

# ==========================================
# 2. THE JUDGE AGENT (Evaluates the output)
# ==========================================
class EvaluationResult(BaseModel):
    is_valid: bool = Field(description="True if the answer perfectly follows rules and has no hallucinations.")
    feedback: str = Field(description="If False, explain EXACTLY what the generator did wrong. If True, write 'APPROVED'.")

def evaluate_answer(state: AgentState):
    print("\n[V5] Agent 4 (The Judge) is reviewing the answer...")
    llm = get_llm(state.get("llm_provider", "groq"))
    structured_judge = llm.with_structured_output(EvaluationResult)
    
    question = state["messages"][0].content
    generated_answer = state["messages"][-1].content
    
    prompt = f"""
    You are a strict QA Judge. Evaluate the Generated Answer against the Context.
    
    QUESTION: {question}
    CONTEXT: {state['context']}
    GENERATED ANSWER: {generated_answer}
    
    FAIL THE ANSWER IF:
    1. It hallucinates names or facts not explicitly in the context (e.g. confusing a metaphor for a real person).
    2. It uses the wrong citation format (e.g., using [1] instead of (Source: filename, Page X)).
    3. It does not answer the question.
    """
    
    evaluation = structured_judge.invoke([HumanMessage(content=prompt)])
    
    if evaluation.is_valid:
        print("[V5] Judge Verdict: ✅ APPROVED")
        return {"feedback": "APPROVED"}
    else:
        print(f"[V5] Judge Verdict: ❌ REJECTED. Reason: {evaluation.feedback}")
        return {"feedback": evaluation.feedback}

# ==========================================
# 3. CONDITIONAL ROUTING (The Loop)
# ==========================================
def route_evaluation(state: AgentState):
    feedback = state.get("feedback", "")
    retries = state.get("generation_retries", 0)
    
    if feedback == "APPROVED":
        return END
    elif retries >= 3:
        print("[V5] 🛑 MAX RETRIES REACHED. Releasing flawed answer to user.")
        return END
    else:
        print(f"[V5] 🔄 LOOPING BACK TO GENERATOR (Attempt {retries + 1}/3)")
        return "generate"

# ==========================================
# V5 GRAPH BUILDING
# ==========================================
v5_workflow = StateGraph(AgentState)

# Add Nodes
v5_workflow.add_node("rewrite", rewrite_query)
v5_workflow.add_node("retrieve", multi_query_hybrid_retrieve)
v5_workflow.add_node("generate", generate_answer)
v5_workflow.add_node("evaluate", evaluate_answer)

# Add Edges
v5_workflow.set_entry_point("rewrite")
v5_workflow.add_edge("rewrite", "retrieve")
v5_workflow.add_edge("retrieve", "generate")
v5_workflow.add_edge("generate", "evaluate")

# Add Conditional Edge!
v5_workflow.add_conditional_edges("evaluate", route_evaluation)

v5_app = v5_workflow.compile()