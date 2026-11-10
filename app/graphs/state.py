from typing import TypedDict, List, Annotated
from langchain_core.messages import BaseMessage
from operator import add

def merge_context_blocks(existing: list, update: list) -> list:
    """
    Custom reducer for context_blocks:
    Allows parallel agents to append blocks concurrently, while allowing supervisor
    to cleanly reset the context blocks at the start of a new conversational turn.
    """
    if update is None:
        return existing or []
    if not isinstance(update, list):
        update = [update]
    if "__RESET__" in update:
        return [x for x in update if x != "__RESET__"]
    return (existing or []) + update

class AgentState(TypedDict, total=False):
    # Tenant & Ownership Scoping
    user_id: str
    authorized_document_names: List[str]
    
    # Core Chat & Execution
    messages: Annotated[List[BaseMessage], add]
    system_prompt: str
    context: str
    document_name: str 
    document_names: List[str] 
    llm_provider: str
    decision_provider: str
    decision_model: str
    enhancer_provider: str
    
    # Query Analysis, Enhancement & Routing
    enhanced_query: str
    is_follow_up: bool
    search_queries: List[str]
    entities: List[str]
    sql_query: str
    
    # Toggles
    use_rag: bool
    use_okf: bool
    
    # V8 Parallel Orchestrator State
    context_blocks: Annotated[List[str], merge_context_blocks]
    needs_rag: bool
    needs_okf: bool
    needs_sql: bool
    agents_executed: List[str]
    
    # Legacy Self-Correction Fields (V5)
    generation_retries: int 
    feedback: str

    # Observability & Evaluation State
    reranker_scores: List[float]
    tool_success: bool
    context_tokens_used: int
