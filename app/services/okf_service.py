import os
import json
from langchain_core.messages import HumanMessage
from app.services.llm_factory import get_llm
from app.models.schemas import OKFExtraction

OKF_STORAGE_FILE = "okf_knowledge_graph.json"

def load_okf_graph() -> dict:
    """Loads the Open Knowledge Format graph from disk."""
    if os.path.exists(OKF_STORAGE_FILE):
        with open(OKF_STORAGE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_okf_graph(graph_data: dict):
    """Saves the OKF graph to disk."""
    with open(OKF_STORAGE_FILE, "w", encoding="utf-8") as f:
        json.dump(graph_data, f, indent=4)

def extract_okf_from_text(text: str, document_name: str, page_num: int):
    """
    Uses a small LLM to extract structured OKF Triples from raw text.
    """
    print(f"[OKF] Extracting knowledge from {document_name} (Page {page_num})...")
    
    # Use our fast, free Groq model
    llm = get_llm("groq")
    structured_llm = llm.with_structured_output(OKFExtraction)
    
    prompt = f"""
    You are an Open Knowledge Format (OKF) extraction engine.
    Extract the most important objective facts from the text below.
    Format them strictly as Subject-Predicate-Object triples.
    Keep entities short and concise. Do not extract conversational filler.
    
    TEXT:
    {text}
    """
    
    try:
        response = structured_llm.invoke([HumanMessage(content=prompt)])
        
        graph = load_okf_graph()
        if document_name not in graph:
            graph[document_name] = []
            
        for triple in response.triples:
            triple_dict = triple.model_dump()
            
            # ⚡ PYTHON ADDS THE PAGE NUMBER HERE, NOT THE LLM! ⚡
            triple_dict["source_page"] = page_num
            
            graph[document_name].append(triple_dict)
            print(f"  -> [OKF FACT]: {triple.subject} | {triple.predicate} | {triple.object}")
            
        save_okf_graph(graph)
        
    except Exception as e:
        print(f"[OKF] Failed to extract from chunk: {e}")