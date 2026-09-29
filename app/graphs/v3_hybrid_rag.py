from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage
from langchain_community.retrievers import BM25Retriever
from app.graphs.state import AgentState
from app.services.llm_factory import get_llm
from app.services.vector_store import get_vector_store
from app.services.reranker import rerank_documents
from app.services.fusion import reciprocal_rank_fusion

def hybrid_retrieve(state: AgentState):
    query = state["messages"][-1].content
    doc_name = state.get("document_name")
    vector_store = get_vector_store()
    
    # ==========================================
    # LANE A: DENSE RETRIEVAL (Pinecone / Meaning)
    # ==========================================
    print("\n[V3] Executing Lane A: Dense Search (Pinecone)...")
    search_kwargs = {"k": 20}
    if doc_name:
        search_kwargs["filter"] = {"document_name": doc_name}
        print(f"[V3] Applying filter for document: {doc_name}")
        
    pinecone_retriever = vector_store.as_retriever(search_kwargs=search_kwargs)
    dense_docs = pinecone_retriever.invoke(query)
    
    # ==========================================
    # LANE B: SPARSE RETRIEVAL (BM25 / Keywords)
    # ==========================================
    print("[V3] Executing Lane B: Sparse Search (BM25)...")
    
    # To simulate an ElasticSearch keyword index locally, we pull the top 100 loosely 
    # matched documents from Pinecone and run the strict BM25 keyword math across them.
    corpus_kwargs = {"k": 100}
    if doc_name:
         corpus_kwargs["filter"] = {"document_name": doc_name}
         
    corpus_docs = vector_store.similarity_search(query=query, **corpus_kwargs)
    
    if corpus_docs:
        bm25_retriever = BM25Retriever.from_documents(corpus_docs)
        bm25_retriever.k = 20
        sparse_docs = bm25_retriever.invoke(query)
    else:
        sparse_docs = []

    # ==========================================
    # STAGE 3: RECIPROCAL RANK FUSION (RRF)
    # ==========================================
    fused_docs = reciprocal_rank_fusion(dense_docs, sparse_docs)
    
    # ==========================================
    # STAGE 4: CROSS-ENCODER RERANKING
    # ==========================================
    print(f"[V3] Reranking Top Candidates via Cross-Encoder...")
    best_docs = rerank_documents(query=query, documents=fused_docs, top_n=5)
    
    # ==========================================
    # CONTEXT CONSTRUCTION
    # ==========================================
    context_parts = []
    for doc in best_docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        doc_type = doc.metadata.get("type", "text") 
        method = doc.metadata.get("extraction_method", "standard_text")
        
        context_parts.append(f"[Source: {source} | Page: {page} | Type: {doc_type} | Extracted via: {method}]:\n{doc.page_content}")
        
    final_context = "\n\n".join(context_parts)
    return {"context": final_context}

def generate_answer(state: AgentState):
    llm = get_llm(state.get("llm_provider", "groq"))
    
    full_system_prompt = f"""
    {state.get('system_prompt', 'You are a highly accurate enterprise assistant.')}
    
    You are answering a user's question based ONLY on the provided context below. 
    
    RULES:
    1. If the answer is not contained in the context, say "I cannot answer this based on the provided documents." Do not guess.
    2. You MUST cite your sources for every claim you make.
    
    CONTEXT:
    {state['context']}
    """
    
    messages = [SystemMessage(content=full_system_prompt)] + state["messages"]
    response = llm.invoke(messages)
    
    return {"messages": [response]}

# --- V3 GRAPH BUILDING ---
v3_workflow = StateGraph(AgentState)
v3_workflow.add_node("retrieve", hybrid_retrieve)
v3_workflow.add_node("generate", generate_answer)

v3_workflow.set_entry_point("retrieve")
v3_workflow.add_edge("retrieve", "generate")
v3_workflow.add_edge("generate", END)

v3_app = v3_workflow.compile()