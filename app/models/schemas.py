from pydantic import BaseModel, Field
from typing import List, Optional, Union

# --- EXISTING CHAT REQUEST ---
class ChatRequest(BaseModel):
    query: str
    thread_id: str        # <--- REQUIRED
    user_id: str          # <--- REQUIRED (To fetch long-term smart memory)
    system_prompt: Optional[str] = "You are a helpful assistant."
    use_rag: bool = False
    use_okf: bool = False
    rag_version: Optional[str] = "v7" 
    llm_provider: Optional[str] = "groq"
    decision_provider: Optional[str] = "groq"
    decision_model: Optional[str] = None
    document_name: Optional[Union[str, List[str]]] = None

# --- NEW OKF SCHEMAS ---
class OKFTriple(BaseModel):
    subject: str = Field(description="The main entity (e.g., 'Pablo Neruda', 'Company X')")
    predicate: str = Field(description="The relationship (e.g., 'ate', 'acquired', 'is located in')")
    object: str = Field(description="The target entity or value (e.g., 'Lobster', 'Startup Y', 'London')")
    # source_page: Optional[int] = Field(description="Page number this fact was found on")

class OKFExtraction(BaseModel):
    triples: List[OKFTriple] = Field(description="List of factual triples extracted from the text.")
    
class UserCreate(BaseModel):
    username: str

class ThreadCreate(BaseModel):
    user_id: str
    title: str = "New Chat"