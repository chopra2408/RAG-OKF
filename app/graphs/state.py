from typing import TypedDict, List, Annotated
from langchain_core.messages import BaseMessage
from operator import add

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add]
    system_prompt: str
    context: str
    document_name: str 
    llm_provider: str
    search_queries: List[str]
    generation_retries: int 
    feedback: str
    # --- NEW: Master Toggles ---
    use_rag: bool
    use_okf: bool