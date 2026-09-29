from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage
from app.graphs.state import AgentState
from app.services.llm_factory import get_llm
from app.services.vector_store import get_vector_store
from app.services.reranker import rerank_documents

def advanced_retrieve(state: AgentState):
    query = state["messages"][-1].content
    vector_store = get_vector_store()
    
    # 1. PHASE 1: BROAD SEARCH (k=40)
    search_kwargs = {"k": 40}
    
    doc_name = state.get("document_name")
    if doc_name:
        search_kwargs["filter"] = {"document_name": doc_name}
        print(f"[V2] Applying filter for document: {doc_name}")
    
    retriever = vector_store.as_retriever(search_kwargs=search_kwargs)
    
    print(f"[V2] Fetching Top 40 candidates from Pinecone...")
    broad_docs = retriever.invoke(query)
    
    # 2. PHASE 2: CROSS-ENCODER RERANKING
    print(f"[V2] Reranking candidates...")
    best_docs = rerank_documents(query=query, documents=broad_docs, top_n=5)
    
    # 3. CONTEXT CONSTRUCTION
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
    3. Use the metadata provided in the context blocks to write your citations.
    
    CONTEXT:
    {state['context']}
    """
    
    messages = [SystemMessage(content=full_system_prompt)] + state["messages"]
    response = llm.invoke(messages)
    
    return {"messages": [response]}

# --- V2 GRAPH BUILDING ---
v2_workflow = StateGraph(AgentState)
v2_workflow.add_node("retrieve", advanced_retrieve)
v2_workflow.add_node("generate", generate_answer)

v2_workflow.set_entry_point("retrieve")
v2_workflow.add_edge("retrieve", "generate")
v2_workflow.add_edge("generate", END)

v2_app = v2_workflow.compile()