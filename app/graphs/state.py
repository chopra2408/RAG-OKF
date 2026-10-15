from typing import TypedDict, List, Annotated
from langchain_core.messages import BaseMessage
from operator import add

class AgentState(TypedDict, total=False):
    # Core Chat & Execution
    messages: Annotated[List[BaseMessage], add]
    system_prompt: str
    context: str
    document_name: str 
    document_names: List[str] 
    llm_provider: str
    decision_provider: str
    decision_model: str
    
    # Query Analysis & Routing
    search_queries: List[str]
    entities: List[str]
    sql_query: str
    
    # Toggles
    use_rag: bool
    use_okf: bool
    
    # V8 Parallel Orchestrator State
    # Annotated with `add` so parallel agents safely append context blocks simultaneously
    context_blocks: Annotated[List[str], add]
    needs_rag: bool
    needs_okf: bool
    needs_sql: bool
    
    # Legacy Self-Correction Fields (V5)
    generation_retries: int 
    feedback: str

    # Observability & Evaluation State
    reranker_scores: List[float]
    tool_success: bool
    context_tokens_used: int