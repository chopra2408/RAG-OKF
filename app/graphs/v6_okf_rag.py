from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field
import json
import os
from app.graphs.state import AgentState
from app.services.llm_factory import get_llm
from app.services.okf_service import OKF_STORAGE_FILE

# ==========================================
# 1. ENTITY EXTRACTION AGENT
# ==========================================
class QueryEntities(BaseModel):
    entities: list[str] = Field(description="List of core entities in the user's query (e.g., names, places, objects).")

def extract_entities(state: AgentState):
    query = state["messages"][-1].content
    print(f"\n[V6] Extracting entities from query: '{query}'")
    
    llm = get_llm(state.get("llm_provider", "groq"))
    structured_llm = llm.with_structured_output(QueryEntities)
    
    prompt = f"Extract the 1 or 2 most important entities (nouns/names) from this question: {query}"
    response = structured_llm.invoke([HumanMessage(content=prompt)])
    
    print(f"[V6] Extracted Entities: {response.entities}")
    # We repurpose the search_queries field in our state to hold these entities
    return {"search_queries": response.entities}

# ==========================================
# 2. THE OKF GRAPH RETRIEVER
# ==========================================
def okf_retrieve(state: AgentState):
    entities = state.get("search_queries", [])
    doc_name = state.get("document_name")
    
    print("[V6] Traversing the Open Knowledge Graph...")
    
    context_triples = []
    
    # Load the JSON graph
    if os.path.exists(OKF_STORAGE_FILE):
        with open(OKF_STORAGE_FILE, "r", encoding="utf-8") as f:
            graph = json.load(f)
            
            # If the user specified a document, only search that document's graph
            docs_to_search = [doc_name] if doc_name and doc_name in graph else graph.keys()
            
            for doc in docs_to_search:
                for triple in graph[doc]:
                    # Check if any of our extracted entities exist in the subject or object
                    subject = triple.get("subject", "").lower()
                    obj = triple.get("object", "").lower()
                    
                    for entity in entities:
                        ent_lower = entity.lower()
                        # If the entity is found in the graph, grab the fact!
                        if ent_lower in subject or ent_lower in obj:
                            fact = f"[{doc}] {triple['subject']} | {triple['predicate']} | {triple['object']}"
                            if fact not in context_triples:
                                context_triples.append(fact)
                                
    if not context_triples:
        print("[V6] No exact entity matches found in the OKF Graph.")
        final_context = "No relevant facts found in the knowledge graph."
    else:
        print(f"[V6] Found {len(context_triples)} factual connections!")
        final_context = "KNOWLEDGE GRAPH FACTS:\n" + "\n".join(context_triples)
        
    print("\n--- WHAT THE LLM SEES (OKF GRAPH) ---")
    print(final_context)
    print("-------------------------------------\n")
        
    return {"context": final_context}

# ==========================================
# 3. GENERATOR
# ==========================================
def generate_answer(state: AgentState):
    llm = get_llm(state.get("llm_provider", "groq"))
    
    prompt = f"""
    You are an AI assistant powered by a Knowledge Graph.
    Answer the user's question using ONLY the factual triples provided below.
    If the facts don't contain the answer, say "I don't know."
    
    {state['context']}
    """
    
    messages = [SystemMessage(content=prompt)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

# ==========================================
# V6 GRAPH BUILDING
# ==========================================
v6_workflow = StateGraph(AgentState)

v6_workflow.add_node("extract", extract_entities)
v6_workflow.add_node("retrieve", okf_retrieve)
v6_workflow.add_node("generate", generate_answer)

v6_workflow.set_entry_point("extract")
v6_workflow.add_edge("extract", "retrieve")
v6_workflow.add_edge("retrieve", "generate")
v6_workflow.add_edge("generate", END)

v6_app = v6_workflow.compile()