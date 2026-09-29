from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.retrievers import BM25Retriever
from pydantic import BaseModel, Field
import json
import os

from app.graphs.state import AgentState
from app.services.llm_factory import get_llm
from app.services.vector_store import get_vector_store
from app.services.reranker import rerank_documents
from app.services.fusion import reciprocal_rank_fusion
from app.services.okf_service import OKF_STORAGE_FILE

import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

# ==========================================
# 1. THE UNIFIED ANALYZER AGENT
# ==========================================
class QueryAnalysis(BaseModel):
    search_queries: list[str] = Field(description="3 optimized search queries for a vector database.")
    entities: list[str] = Field(description="1 or 2 core entities (nouns/names) for a Knowledge Graph lookup.")

def analyze_query(state: AgentState):
    # Only run the LLM if we actually need to search something!
    if not state.get("use_rag") and not state.get("use_okf"):
        return {"search_queries": []}

    query = state["messages"][-1].content
    print(f"\n[V7] Analyzing Query: '{query}'")
    
    llm = get_llm(state.get("llm_provider", "groq"))
    structured_llm = llm.with_structured_output(QueryAnalysis)
    
    prompt = f"""
    Analyze this user query: "{query}"
    1. Write 3 optimized search queries (mix of semantic and keyword).
    2. Extract the 1 or 2 most important entities (Names, Places, Objects).
    """
    
    response = structured_llm.invoke([HumanMessage(content=prompt)])
    print(f"[V7] Extracted Queries: {response.search_queries}")
    print(f"[V7] Extracted Entities: {response.entities}")
    
    # We will pass the entities as a secret string at the end of the queries list
    # (A quick hack to avoid changing our State schema again)
    return {"search_queries": response.search_queries + ["ENTITIES_START_HERE"] + response.entities}

# ==========================================
# 2. THE MASTER RETRIEVER (Fuses RAG & OKF)
# ==========================================
def master_retrieve(state: AgentState):
    context_blocks = []
    doc_name = state.get("document_name")
    
    # Parse out our queries and entities from the analyzer
    raw_list = state.get("search_queries", [])
    if "ENTITIES_START_HERE" in raw_list:
        split_idx = raw_list.index("ENTITIES_START_HERE")
        queries = raw_list[:split_idx]
        entities = raw_list[split_idx+1:]
    else:
        queries = raw_list
        entities = []

    # ---------------------------------------------------------
    # A. EXECUTE OKF KNOWLEDGE GRAPH (If Enabled)
    # ---------------------------------------------------------
    if state.get("use_okf"):
        print("[V7] 🧠 Executing OKF Graph Retrieval...")
        okf_triples = []
        if os.path.exists(OKF_STORAGE_FILE):
            with open(OKF_STORAGE_FILE, "r", encoding="utf-8") as f:
                graph = json.load(f)
                docs_to_search = [doc_name] if doc_name and doc_name in graph else graph.keys()
                
                for doc in docs_to_search:
                    for triple in graph[doc]:
                        subj, obj = triple.get("subject", "").lower(), triple.get("object", "").lower()
                        for ent in entities:
                            if ent.lower() in subj or ent.lower() in obj:
                                fact = f"[{doc}] {triple['subject']} | {triple['predicate']} | {triple['object']}"
                                if fact not in okf_triples:
                                    okf_triples.append(fact)
                                    
        if okf_triples:
            context_blocks.append("--- VERIFIED KNOWLEDGE GRAPH FACTS ---\n" + "\n".join(okf_triples))
            print(f"[V7] Found {len(okf_triples)} OKF facts.")

    # ---------------------------------------------------------
    # B. EXECUTE VECTOR/BM25 RAG (If Enabled)
    # ---------------------------------------------------------
    if state.get("use_rag"):
        print("[V7] 📚 Executing Hybrid Vector/BM25 Retrieval...")
        vector_store = get_vector_store()
        all_dense = []
        all_sparse = []
        
        for q in queries:
            search_kwargs, corpus_kwargs = {"k": 10}, {"k": 50}
            if doc_name:
                search_kwargs["filter"] = {"document_name": doc_name}
                corpus_kwargs["filter"] = {"document_name": doc_name}
                
            all_dense.extend(vector_store.as_retriever(search_kwargs=search_kwargs).invoke(q))
            corpus_docs = vector_store.similarity_search(query=q, **corpus_kwargs)
            if corpus_docs:
                bm25_retriever = BM25Retriever.from_documents(corpus_docs)
                bm25_retriever.k = 10
                all_sparse.extend(bm25_retriever.invoke(q))

        fused_docs = reciprocal_rank_fusion(all_dense, all_sparse)
        best_docs = rerank_documents(query=state["messages"][-1].content, documents=fused_docs, top_n=3)
        
        rag_text = []
        for doc in best_docs:
            rag_text.append(f"[Page {doc.metadata.get('page', '?')}]: {doc.page_content}")
            
        if rag_text:
            context_blocks.append("--- RETRIEVED DOCUMENT TEXT ---\n" + "\n\n".join(rag_text))
            
    # Combine everything!
    final_context = "\n\n".join(context_blocks)
    
    print("\n--- ULTIMATE MASTER CONTEXT ---")
    print(final_context)
    print("-------------------------------\n")
    
    return {"context": final_context}

# ==========================================
# 3. GENERATOR
# ==========================================
def generate_answer(state: AgentState):
    llm = get_llm(state.get("llm_provider", "groq"))
    prompt = f"""
    {state.get('system_prompt', 'You are a highly accurate enterprise assistant.')}
    Answer using ONLY the context provided.
    
    CONTEXT: 
    {state['context']}
    """
    messages = [SystemMessage(content=prompt)] + state["messages"]
    return {"messages": [llm.invoke(messages)]}

# ==========================================
# V7 GRAPH BUILDING
# ==========================================
v7_workflow = StateGraph(AgentState)
v7_workflow.add_node("analyze", analyze_query)
v7_workflow.add_node("retrieve", master_retrieve)
v7_workflow.add_node("generate", generate_answer)

v7_workflow.set_entry_point("analyze")
v7_workflow.add_edge("analyze", "retrieve")
v7_workflow.add_edge("retrieve", "generate")
v7_workflow.add_edge("generate", END)

db_conn = sqlite3.connect("memory.db", check_same_thread=False)
memory = SqliteSaver(db_conn)

v7_app = v7_workflow.compile(checkpointer=memory)