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
from app.services.sql_tool import get_database_schema, execute_sql_query
from langchain_core.output_parsers import JsonOutputParser

# ==========================================
# 1. THE UNIFIED ANALYZER AGENT
# ==========================================
class QueryAnalysis(BaseModel):
    search_queries: list[str] = Field(description="3 optimized search queries for a vector database.")
    entities: list[str] = Field(description="1 or 2 core entities (nouns/names) for a Knowledge Graph lookup.")
    sql_query: str = Field(description="If the user asks for math, counts, or aggregation on a dataset, write a SQLite SELECT query. Otherwise, leave empty.", default="")
    
import re

# ==========================================
# 1. ROBUST ENTITY MATCHER (TOKEN & MORPHOLOGY)
# ==========================================
def entity_matches_triple(entity: str, subject: str, obj: str) -> bool:
    """
    Robust semantic matcher for entities against knowledge graph triples.
    Catches exact matches, substrings, plural/singular forms, and morphological prefixes.
    """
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
        
    # Morphological prefix match (e.g. 'engineer' vs 'engineering', 'developer' vs 'development')
    for et in e_tokens:
        for tt in target_tokens:
            if len(et) >= 4 and len(tt) >= 4:
                if et.startswith(tt[:4]) or tt.startswith(et[:4]):
                    return True
    return False

# ==========================================
# 2. THE UNIFIED ANALYZER AGENT
# ==========================================
def analyze_query(state: AgentState):
    if not state.get("use_rag") and not state.get("use_okf"):
        return {"search_queries": [], "entities": [], "sql_query": ""}

    query = state["messages"][-1].content
    print(f"\n========================================================")
    print(f"[V7-ANALYZER] 🎯 Processing User Query: '{query}'")
    print(f"========================================================")
    
    schema_info = get_database_schema()
    llm = get_llm(state.get("llm_provider", "groq"))
    
    # ⚡ THE BULLETPROOF JSON PARSER ⚡
    parser = JsonOutputParser(pydantic_object=QueryAnalysis)
    
    prompt = f"""
    Analyze this user query: "{query}"
    1. Write 3 optimized search queries.
    2. Extract 1 or 2 entities.
    3. DATA ANALYST MODE: If the user is asking to analyze a spreadsheet, write a SQLite query to answer their question using the schema below.
    
    DATABASE SCHEMA:
    {schema_info}
    
    {parser.get_format_instructions()}
    """
    
    try:
        chain = llm | parser
        response_dict = chain.invoke([HumanMessage(content=prompt)])
        
        search_queries = response_dict.get("search_queries", [])
        entities = response_dict.get("entities", [])
        sql_query = response_dict.get("sql_query", "")
        
        print(f"[V7-ANALYZER] 🔍 Search Queries ({len(search_queries)}): {search_queries}")
        print(f"[V7-ANALYZER] 🏷️ Extracted Entities: {entities}")
        if sql_query and sql_query.strip():
            print(f"[V7-ANALYZER] 📊 Generated SQL: {sql_query}")
        else:
            print(f"[V7-ANALYZER] ℹ️ Document Query Mode (No SQL required)")
            
        return {
            "search_queries": search_queries,
            "entities": entities,
            "sql_query": sql_query
        }
        
    except Exception as e:
        print(f"[V7-ANALYZER] ⚠️ Parsing fallback triggered: {e}")
        return {
            "search_queries": [query],
            "entities": [],
            "sql_query": ""
        }

# ==========================================
# 3. THE MASTER RETRIEVER (Fuses RAG & OKF)
# ==========================================
def master_retrieve(state: AgentState):
    context_blocks = []
    doc_name = state.get("document_name")
    raw_query = state["messages"][-1].content
    
    # Backward-compatible unpacking for state
    raw_list = state.get("search_queries", [])
    if isinstance(raw_list, list) and "ENTITIES_START_HERE" in raw_list:
        split_idx = raw_list.index("ENTITIES_START_HERE")
        queries = raw_list[:split_idx]
        entities_and_sql = raw_list[split_idx+1:]
        if "SQL_STARTS_HERE" in entities_and_sql:
            sql_idx = entities_and_sql.index("SQL_STARTS_HERE")
            entities = entities_and_sql[:sql_idx]
            sql_query = entities_and_sql[sql_idx+1]
        else:
            entities = entities_and_sql
            sql_query = ""
    else:
        queries = state.get("search_queries") or [raw_query]
        entities = state.get("entities") or []
        sql_query = state.get("sql_query") or ""

    # ---------------------------------------------------------
    # A. EXECUTE OKF KNOWLEDGE GRAPH (If Enabled)
    # ---------------------------------------------------------
    if state.get("use_okf"):
        print(f"\n[V7-OKF] 🧠 Executing Knowledge Graph Search for entities: {entities}")
        okf_triples = []
        if os.path.exists(OKF_STORAGE_FILE):
            with open(OKF_STORAGE_FILE, "r", encoding="utf-8") as f:
                graph = json.load(f)
                docs_to_search = [doc_name] if doc_name and doc_name in graph else graph.keys()
                
                for doc in docs_to_search:
                    for triple in graph.get(doc, []):
                        subj = triple.get("subject", "")
                        obj = triple.get("object", "")
                        pred = triple.get("predicate", "")
                        
                        for ent in entities:
                            if entity_matches_triple(ent, subj, obj):
                                fact = f"[{doc}] {subj} | {pred} | {obj}"
                                if fact not in okf_triples:
                                    okf_triples.append(fact)
                                    print(f"  -> [OKF MATCH] Entity '{ent}' matched: {subj} -> {pred} -> {obj}")
                                break
                                    
        if okf_triples:
            context_blocks.append("--- VERIFIED KNOWLEDGE GRAPH FACTS ---\n" + "\n".join(okf_triples))
            print(f"[V7-OKF] ✅ Retrieved {len(okf_triples)} Knowledge Graph facts.")
        else:
            print("[V7-OKF] ℹ️ No matching Knowledge Graph facts found.")

    # ---------------------------------------------------------
    # B. EXECUTE VECTOR/BM25 HYBRID RAG (If Enabled)
    # ---------------------------------------------------------
    if state.get("use_rag"):
        print(f"\n[V7-RAG] 📚 Executing Hybrid Vector + BM25 Retrieval...")
        vector_store = get_vector_store()
        all_dense = []
        all_sparse = []
        
        # ⚡ SMART VAULT BM25: If document exists in okf_vault, index 100% of it!
        vault_chunks = []
        if doc_name:
            base_doc = os.path.splitext(doc_name)[0].replace(" ", "_")
            vault_path = os.path.join("okf_vault", f"{base_doc}.md")
            if os.path.exists(vault_path):
                try:
                    from langchain_text_splitters import MarkdownTextSplitter
                    from langchain_core.documents import Document as LCDoc
                    with open(vault_path, "r", encoding="utf-8") as vf:
                        vault_text = vf.read()
                    splitter = MarkdownTextSplitter(chunk_size=1200, chunk_overlap=200)
                    splits = splitter.split_text(vault_text)
                    vault_chunks = [
                        LCDoc(page_content=chunk, metadata={"document_name": doc_name, "source": vault_path, "chunk_id": idx})
                        for idx, chunk in enumerate(splits)
                    ]
                    print(f"[V7-BM25] ⚡ Full-Corpus BM25: Loaded all {len(vault_chunks)} chunks from OKF Vault ({vault_path})")
                except Exception as ve:
                    print(f"[V7-BM25] ⚠️ Vault index notice: {ve}")
        
        # Pre-build Vault BM25 index ONCE outside the query loop for performance
        vault_bm25 = None
        if vault_chunks:
            vault_bm25 = BM25Retriever.from_documents(vault_chunks)
            vault_bm25.k = 10
            print(f"[V7-BM25] ⚡ Initialized Full-Corpus BM25 Index over {len(vault_chunks)} chunks.")
        
        for q in queries:
            search_kwargs = {"k": 10}
            if doc_name:
                search_kwargs["filter"] = {"document_name": doc_name}
                
            all_dense.extend(vector_store.as_retriever(search_kwargs=search_kwargs).invoke(q))
            
            # Sparse Lane
            if vault_bm25:
                all_sparse.extend(vault_bm25.invoke(q))
            else:
                corpus_kwargs = {"k": 50}
                if doc_name:
                    corpus_kwargs["filter"] = {"document_name": doc_name}
                corpus_docs = vector_store.similarity_search(query=q, **corpus_kwargs)
                if corpus_docs:
                    bm25_retriever = BM25Retriever.from_documents(corpus_docs)
                    bm25_retriever.k = 10
                    all_sparse.extend(bm25_retriever.invoke(q))

        print(f"[V7-RAG] 🔀 Running Reciprocal Rank Fusion on {len(all_dense)} Dense + {len(all_sparse)} Sparse results...")
        fused_docs = reciprocal_rank_fusion(all_dense, all_sparse)
        
        print(f"[V7-RAG] 🎯 Cross-Encoder Reranking top candidates for query: '{raw_query}'...")
        best_docs = rerank_documents(query=raw_query, documents=fused_docs, top_n=3)
        
        rag_text = []
        for doc in best_docs:
            rag_text.append(f"[Page {doc.metadata.get('page', doc.metadata.get('chunk_id', '?'))}]: {doc.page_content}")
            
        if rag_text:
            context_blocks.append("--- RETRIEVED DOCUMENT TEXT ---\n" + "\n\n".join(rag_text))
            print(f"[V7-RAG] ✅ Injected {len(rag_text)} reranked document context blocks.")
            
    # ---------------------------------------------------------
    # C. EXECUTE DATA ANALYST SQL TOOL (If LLM wrote a query)
    # ---------------------------------------------------------
    if sql_query and sql_query.strip():
        print(f"\n[V7-SQL] 📊 Data Analyst Mode Triggered!")
        sql_result = execute_sql_query(sql_query)
        sql_context = f"--- DATABASE SQL RESULTS ---\nQuery Executed: {sql_query}\nResults:\n{sql_result}"
        context_blocks.append(sql_context)
    
    # Combine everything!
    final_context = "\n\n".join(context_blocks)
    
    print("\n========================================================")
    print(f"[V7-CONTEXT] Total Context Size: {len(final_context)} characters")
    print("========================================================\n")
    
    return {"context": final_context}

# ==========================================
# 3. GENERATOR
# ==========================================
def generate_answer(state: AgentState):
    llm = get_llm(state.get("llm_provider", "groq"))
    prompt = f"""
    {state.get('system_prompt', 'You are a highly accurate enterprise assistant.')}
    Answer using ONLY the context provided.
    
    CRITICAL INSTRUCTION: You are the final conversational agent. 
    DO NOT output JSON. DO NOT attempt to call any tools. 
    Just read the data in the context and explain the answer to the user in plain, friendly English.
    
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