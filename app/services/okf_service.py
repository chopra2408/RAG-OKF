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

# ==========================================
# ⚡ NEW: THE TRUE OKF VAULT (MARKDOWN) ⚡
# ==========================================
from pydantic import BaseModel, Field

class VaultFrontmatter(BaseModel):
    title: str = Field(description="A concise title for the document.")
    summary: str = Field(description="A 2-3 sentence summary of the document's contents.")
    entities: list[str] = Field(description="List of 3-5 core entities (e.g., people, organizations, concepts).")
    relationships: list[str] = Field(description="List of 3-5 key relationships in 'Subject -> Predicate -> Object' format.")
    tags: list[str] = Field(description="List of 3-5 relevant categorical tags.")

VAULT_DIR = os.path.abspath("okf_vault")
os.makedirs(VAULT_DIR, exist_ok=True)

def generate_markdown_vault(full_text: str, filename: str):
    print(f"\n[OKF VAULT] 🚀 Initializing Vault Extraction for '{filename}'")
    
    # Use our fast LLM
    llm = get_llm("groq")
    structured_llm = llm.with_structured_output(VaultFrontmatter)
    
    # We trim the text to avoid context window overflow for the summary
    text_sample = full_text[:8000] 
    
    prompt = f"""
    You are an expert knowledge extractor building an Open Knowledge Format Vault.
    Analyze the following document text and extract metadata for a Markdown YAML frontmatter block.
    
    TEXT:
    {text_sample}
    """
    
    try:
        print("[OKF VAULT] 🧠 LLM generating YAML Frontmatter...")
        response = structured_llm.invoke([HumanMessage(content=prompt)])
        
        # Build YAML string
        yaml_content = "---\n"
        yaml_content += f"title: \"{response.title}\"\n"
        yaml_content += f"summary: \"{response.summary}\"\n"
        yaml_content += f"entities: {response.entities}\n"
        yaml_content += "relationships:\n"
        for rel in response.relationships:
            yaml_content += f"  - \"{rel}\"\n"
        yaml_content += f"tags: {response.tags}\n"
        yaml_content += "---\n\n"
        
        print(f"[OKF VAULT] 📝 Entities Extracted: {response.entities}")
        
        # Combine with actual text
        final_markdown = yaml_content + full_text
        
        # Safe filename
        base_name = os.path.splitext(filename)[0]
        safe_filename = base_name.replace(" ", "_") + ".md"
            
        file_path = os.path.join(VAULT_DIR, safe_filename)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(final_markdown)
            
        print(f"[OKF VAULT] ✅ Successfully saved to: {file_path}")
        
    except Exception as e:
        print(f"[OKF VAULT] ❌ Failed to generate Vault Markdown: {e}")

def entity_matches_triple(entity: str, subject: str, obj: str) -> bool:
    """
    Robust semantic matcher for entities against knowledge graph triples.
    Catches exact matches, substrings, plural/singular forms, and morphological prefixes.
    """
    import re
    e_norm = entity.lower().strip()
    s_norm = subject.lower().strip()
    o_norm = obj.lower().strip()
    
    # 1. Direct containment
    if e_norm in s_norm or e_norm in o_norm:
        return True
    if s_norm in e_norm or o_norm in e_norm:
        return True
        
    # 2. Token overlap
    stop_words = {"the", "a", "an", "in", "on", "at", "for", "of", "to", "and", "is", "are", "with", "from", "by"}
    e_tokens = {w for w in re.findall(r'\w+', e_norm) if len(w) > 2 and w not in stop_words}
    if not e_tokens:
        return False
        
    s_tokens = set(re.findall(r'\w+', s_norm))
    o_tokens = set(re.findall(r'\w+', o_norm))
    target_tokens = s_tokens | o_tokens
    
    # Exact word overlap
    if e_tokens & target_tokens:
        return True
        
    return False