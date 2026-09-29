from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.retrievers import BM25Retriever
from pydantic import BaseModel, Field
from app.graphs.state import AgentState
from app.services.llm_factory import get_llm
from app.services.vector_store import get_vector_store
from app.services.reranker import rerank_documents
from app.services.fusion import reciprocal_rank_fusion

# ==========================================
# 1. THE REWRITER AGENT (Forces JSON output)
# ==========================================
class SearchQueries(BaseModel):
    queries: list[str] = Field(description="List of 3 optimized search queries.")

def rewrite_query(state: AgentState):
    original_query = state["messages"][-1].content
    print(f"\n[V4] Original User Query: '{original_query}'")
    print("[V4] Agent 1 (Rewriter) is thinking...")
    
    llm = get_llm(state.get("llm_provider", "groq"))
    
    # We bind the LLM to our Pydantic schema so it CANNOT output conversational garbage
    structured_llm = llm.with_structured_output(SearchQueries)
    
    prompt = f"""
    You are an expert search query generator. 
    Your goal is to take a user's prompt and write 3 optimized search queries to find the answer in a Vector/Keyword database.
    1. One query should focus on exact keywords.
    2. One query should focus on semantic meaning.
    3. One query should be a broader rephrasing.
    
    User Prompt: {original_query}
    """
    
    response = structured_llm.invoke([HumanMessage(content=prompt)])
    
    print("[V4] Agent 1 generated these optimized queries:")
    for i, q in enumerate(response.queries):
        print(f"  {i+1}. {q}")
        
    return {"search_queries": response.queries}

# ==========================================
# 2. THE MULTI-QUERY HYBRID RETRIEVER (The Tool)
# ==========================================
def multi_query_hybrid_retrieve(state: AgentState):
    queries = state.get("search_queries", [state["messages"][-1].content])
    doc_name = state.get("document_name")
    vector_store = get_vector_store()
    
    all_dense_docs = []
    all_sparse_docs = []
    
    print("\n[V4] Firing Hybrid Search for ALL queries...")
    
    # Loop through all 3 queries and blast the databases!
    for query in queries:
        search_kwargs = {"k": 15}
        corpus_kwargs = {"k": 50}
        if doc_name:
            search_kwargs["filter"] = {"document_name": doc_name}
            corpus_kwargs["filter"] = {"document_name": doc_name}
            
        # Dense (Pinecone)
        pinecone_retriever = vector_store.as_retriever(search_kwargs=search_kwargs)
        all_dense_docs.extend(pinecone_retriever.invoke(query))
        
        # Sparse (BM25)
        corpus_docs = vector_store.similarity_search(query=query, **corpus_kwargs)
        if corpus_docs:
            bm25_retriever = BM25Retriever.from_documents(corpus_docs)
            bm25_retriever.k = 15
            all_sparse_docs.extend(bm25_retriever.invoke(query))

    # Stage 3: Massive RRF Fusion (Deduplicates the giant pile of docs)
    fused_docs = reciprocal_rank_fusion(all_dense_docs, all_sparse_docs)
    
    # Stage 4: Cross-Encoder Reranking
    print(f"[V4] Reranking Top Candidates via Cross-Encoder...")
    best_docs = rerank_documents(query=state["messages"][-1].content, documents=fused_docs, top_n=5)
    
    # Context Construction
    context_parts = []
    for doc in best_docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        method = doc.metadata.get("extraction_method", "standard_text")
        context_parts.append(f"[Source: {source} | Page: {page} | Extracted via: {method}]:\n{doc.page_content}")
        
    return {"context": "\n\n".join(context_parts)}

# ==========================================
# 3. THE GENERATOR AGENT
# ==========================================
def generate_answer(state: AgentState):
    llm = get_llm(state.get("llm_provider", "groq"))
    
    prompt = f"""
    {state.get('system_prompt', 'You are a highly accurate enterprise assistant.')}
    Answer based ONLY on the context. Cite your sources.
    CONTEXT: {state['context']}
    """
    
    messages = [SystemMessage(content=prompt)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

# ==========================================
# V4 GRAPH BUILDING
# ==========================================
v4_workflow = StateGraph(AgentState)
v4_workflow.add_node("rewrite", rewrite_query)
v4_workflow.add_node("retrieve", multi_query_hybrid_retrieve)
v4_workflow.add_node("generate", generate_answer)

v4_workflow.set_entry_point("rewrite")
v4_workflow.add_edge("rewrite", "retrieve")
v4_workflow.add_edge("retrieve", "generate")
v4_workflow.add_edge("generate", END)

v4_app = v4_workflow.compile()