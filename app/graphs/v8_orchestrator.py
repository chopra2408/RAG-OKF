import os
import json
from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.retrievers import BM25Retriever
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

from app.graphs.state import AgentState
from app.services.llm_factory import get_llm
from app.services.vector_store import get_vector_store
from app.services.reranker import rerank_documents
from app.services.fusion import reciprocal_rank_fusion
from app.services.okf_service import OKF_STORAGE_FILE
from app.services.sql_tool import get_database_schema, execute_sql_query
from app.graphs.v7_master_rag import entity_matches_triple
from app.services.jev_engine import get_jev_engine

import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

# ==========================================
# 1. SUPERVISOR NODE (JEV SYSTEM-1 ROUTER)
# ==========================================
def supervisor_node(state: AgentState):
    query = state["messages"][-1].content
    print(f"\n========================================================")
    print(f"[V8-SUPERVISOR] 🧠 Analyzing Query Intent via JEV: '{query}'")
    print(f"========================================================")
    
    schema_info = get_database_schema()
    
    # ⚡ Launch Modular System 1 Decision Engine
    jev_engine = get_jev_engine(
        provider=state.get("decision_provider", "groq"),
        model=state.get("decision_model")
    )
    
    plan = jev_engine.classify_intent(query, schema_info)
    
    print(f"[V8-SUPERVISOR] 🚀 Spawning Agents -> RAG: {plan.get('needs_rag')} | OKF: {plan.get('needs_okf')} | SQL: {plan.get('needs_sql')}")
    if plan.get("sql_query"):
        print(f"[V8-SUPERVISOR] 🟠 SQL Target: {plan.get('sql_query')}")
    if plan.get("search_queries"):
        print(f"[V8-SUPERVISOR] 🔵 RAG Target: {plan.get('search_queries')}")
    
    return {
        "needs_rag": plan.get("needs_rag", True),
        "needs_okf": plan.get("needs_okf", False),
        "needs_sql": plan.get("needs_sql", False),
        "search_queries": plan.get("search_queries", []),
        "entities": plan.get("entities", []),
        "sql_query": plan.get("sql_query", ""),
        "context_blocks": []
    }

# ==========================================
# 3. DYNAMIC ROUTER
# ==========================================
def route_agents(state: AgentState):
    """Dynamically returns a list of target nodes to run in PARALLEL."""
    active_agents = []
    
    needs_sql = state.get("needs_sql", False)
    needs_rag = state.get("needs_rag", False)
    needs_okf = state.get("needs_okf", False)
    
    # --- SMART OVERRIDE HEURISTIC ---
    # The Data Analyst is self-sufficient for pure DB/analytical queries.
    # We skip RAG & OKF to save tokens and latency unless documents are explicitly requested.
    query = state["messages"][-1].content.lower()
    has_docs = len(state.get("document_names", [])) > 0
    explicit_doc_mention = any(word in query for word in ["document", "pdf", "file", "report", "text", "context", "notes", "policy", "review"])
    
    if needs_sql and not has_docs and not explicit_doc_mention:
        print("[V8-ROUTER] 🧠 Smart Override: Pure DB/analytical query detected. Suppressing RAG & OKF.")
        needs_rag = False
        needs_okf = False
    # --------------------------------

    # Only run the agent if JEV decided it's needed AND it's not globally disabled
    if needs_rag and state.get("use_rag", True):
        active_agents.append("rag_agent")
    if needs_okf and state.get("use_okf", True):
        active_agents.append("okf_agent")
    if needs_sql:
        active_agents.append("sql_agent")
        
    if not active_agents:
        # Failsafe
        active_agents.append("rag_agent")
        
    print(f"[V8-ROUTER] 🔀 Launching parallel execution across: {active_agents}")
    return active_agents

# ==========================================
# 4. THE PARALLEL AGENTS
# ==========================================

def okf_agent(state: AgentState):
    print(f"\n[OKF-AGENT] 🟣 Searching Knowledge Graph for entities: {state.get('entities')}...")
    doc_names = state.get("document_names", [])
    entities = state.get("entities", [])
    
    okf_triples = []
    if os.path.exists(OKF_STORAGE_FILE):
        with open(OKF_STORAGE_FILE, "r", encoding="utf-8") as f:
            graph = json.load(f)
            if not doc_names:
                docs_to_search = list(graph.keys())
            else:
                docs_to_search = [d for d in doc_names if d in graph]
            
            for doc in docs_to_search:
                for triple in graph.get(doc, []):
                    subj, obj, pred = triple.get("subject", ""), triple.get("object", ""), triple.get("predicate", "")
                    for ent in entities:
                        if entity_matches_triple(ent, subj, obj):
                            fact = f"[{doc}] {subj} | {pred} | {obj}"
                            if fact not in okf_triples:
                                okf_triples.append(fact)
                                print(f"  -> [OKF-AGENT MATCH]: {subj} -> {pred} -> {obj}")
                            break
                                
    if okf_triples:
        print(f"[OKF-AGENT] ✅ Found {len(okf_triples)} facts.")
        return {"context_blocks": ["--- VERIFIED KNOWLEDGE GRAPH FACTS ---\n" + "\n".join(okf_triples)]}
    
    print("[OKF-AGENT] ℹ️ No facts found.")
    return {"context_blocks": []}

def rag_agent(state: AgentState):
    print(f"\n[RAG-AGENT] 🔵 Executing Hybrid Vector + BM25 Search...")
    queries = state.get("search_queries") or [state["messages"][-1].content]
    doc_names = state.get("document_names", [])
    
    vector_store = get_vector_store()
    all_dense, all_sparse = [], []
    
    # Vault BM25 Prep - CROSS DOCUMENT
    vault_chunks, vault_bm25 = [], None
    
    vault_files = []
    if not doc_names:
        if os.path.exists("okf_vault"):
            vault_files = [f for f in os.listdir("okf_vault") if f.endswith(".md")]
    else:
        vault_files = [f"{os.path.splitext(doc)[0].replace(' ', '_')}.md" for doc in doc_names]
        
    for v_file in vault_files:
        vault_path = os.path.join("okf_vault", v_file)
        if os.path.exists(vault_path):
            try:
                from langchain_text_splitters import MarkdownTextSplitter
                from langchain_core.documents import Document as LCDoc
                with open(vault_path, "r", encoding="utf-8") as vf:
                    vault_text = vf.read()
                splitter = MarkdownTextSplitter(chunk_size=1200, chunk_overlap=200)
                vault_chunks.extend([LCDoc(page_content=c, metadata={"document_name": v_file.replace(".md", ""), "chunk_id": i}) for i, c in enumerate(splitter.split_text(vault_text))])
            except Exception:
                pass
                
    if vault_chunks:
        vault_bm25 = BM25Retriever.from_documents(vault_chunks)
        vault_bm25.k = 10
        print(f"[RAG-AGENT] ⚡ Loaded Cross-Corpus BM25 Index ({len(vault_chunks)} chunks across {len(vault_files)} docs)")

    for q in queries:
        # Pinecone supports `$in` for list matching in filter
        search_kwargs = {"k": 10}
        corpus_kwargs = {"k": 50}
        
        if doc_names:
            if len(doc_names) > 1:
                search_kwargs["filter"] = {"document_name": {"$in": doc_names}}
                corpus_kwargs["filter"] = {"document_name": {"$in": doc_names}}
            else:
                search_kwargs["filter"] = {"document_name": doc_names[0]}
                corpus_kwargs["filter"] = {"document_name": doc_names[0]}
                
        all_dense.extend(vector_store.as_retriever(search_kwargs=search_kwargs).invoke(q))
        
        if vault_bm25:
            all_sparse.extend(vault_bm25.invoke(q))
        else:
            corpus_docs = vector_store.similarity_search(query=q, **corpus_kwargs)
            if corpus_docs:
                bm25_retriever = BM25Retriever.from_documents(corpus_docs)
                bm25_retriever.k = 10
                all_sparse.extend(bm25_retriever.invoke(q))

    fused_docs = reciprocal_rank_fusion(all_dense, all_sparse)
    best_docs = rerank_documents(query=state["messages"][-1].content, documents=fused_docs, top_n=3)
    
    rag_text = [f"[Page {doc.metadata.get('page', doc.metadata.get('chunk_id', '?'))}]: {doc.page_content}" for doc in best_docs]
        
    if rag_text:
        print(f"[RAG-AGENT] ✅ Found {len(rag_text)} semantic documents.")
        return {"context_blocks": ["--- RETRIEVED DOCUMENT TEXT ---\n" + "\n\n".join(rag_text)]}
    
    print("[RAG-AGENT] ℹ️ No documents found.")
    return {"context_blocks": []}

def sql_agent(state: AgentState):
    print(f"\n[SQL-AGENT] 🟠 Data Analyst Mode Executing...")
    
    query = state["messages"][-1].content
    provider = state.get("llm_provider", "groq") # We can use the primary provider
    
    from app.services.data_analyst import DataAnalystAgent
    analyst = DataAnalystAgent(provider=provider)
    
    analysis_result = analyst.analyze(query)
    print(f"[SQL-AGENT] ✅ Analysis execution complete.")
    
    return {"context_blocks": [analysis_result]}

# ==========================================
# 5. THE SYNTHESIZER
# ==========================================
def synthesizer_node(state: AgentState):
    print(f"\n========================================================")
    print(f"[V8-SYNTHESIZER] 🟢 Compiling insights from parallel agents...")
    
    context_blocks = state.get("context_blocks", [])
    final_context = "\n\n".join(context_blocks)
    
    print(f"[V8-SYNTHESIZER] Total Context Fused: {len(final_context)} characters")
    print(f"========================================================\n")
    
    llm = get_llm(state.get("llm_provider", "groq"))
    prompt = f"""
    {state.get('system_prompt', 'You are a highly accurate enterprise assistant.')}
    Answer using ONLY the context provided by the parallel expert agents below.
    
    CRITICAL INSTRUCTION: Synthesize the data logically. Cite whether it came from the Knowledge Graph, the Documents, or the Database SQL results.
    
    CONTEXT: 
    {final_context}
    """
    
    messages = [SystemMessage(content=prompt)] + state["messages"]
    response = llm.invoke(messages)
    
    return {"messages": [response], "context": final_context}

# ==========================================
# V8 GRAPH COMPILATION
# ==========================================
v8_workflow = StateGraph(AgentState)

# Add Nodes
v8_workflow.add_node("supervisor", supervisor_node)
v8_workflow.add_node("rag_agent", rag_agent)
v8_workflow.add_node("okf_agent", okf_agent)
v8_workflow.add_node("sql_agent", sql_agent)
v8_workflow.add_node("synthesizer", synthesizer_node)

# Set Entry Point
v8_workflow.set_entry_point("supervisor")

# Dynamic Parallel Routing
v8_workflow.add_conditional_edges("supervisor", route_agents, ["rag_agent", "okf_agent", "sql_agent"])

# All Agents converge on Synthesizer
v8_workflow.add_edge("rag_agent", "synthesizer")
v8_workflow.add_edge("okf_agent", "synthesizer")
v8_workflow.add_edge("sql_agent", "synthesizer")

v8_workflow.add_edge("synthesizer", END)

db_conn = sqlite3.connect("memory.db", check_same_thread=False)
memory = SqliteSaver(db_conn)
v8_app = v8_workflow.compile(checkpointer=memory)
