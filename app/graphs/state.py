from typing import TypedDict, List, Annotated
from langchain_core.messages import BaseMessage
from operator import add

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add]
    system_prompt: str
    context: str
    document_name: str 
    document_names: List[str] 
    llm_provider: str
    decision_provider: str
    decision_model: str
    search_queries: List[str]
    entities: List[str]
    sql_query: str
    generation_retries: int 
    feedback: str
    
    # --- LEGACY MASTER TOGGLES (V1-V7) ---
    use_rag: bool
    use_okf: bool
    
    # --- V8 PARALLEL STATE ---
    # We use `add` so parallel agents can safely append their context blocks simultaneously
    context_blocks: Annotated[List[str], add]
    needs_rag: bool
    needs_okf: bool
    needs_sql: bool