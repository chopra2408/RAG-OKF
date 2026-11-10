import os
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.retrievers import BM25Retriever
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

from app.graphs.state import AgentState
from app.services.llm_factory import get_llm
from app.services.vector_store import get_vector_store
from app.services.reranker import rerank_documents, rerank_documents_with_scores
from app.services.fusion import reciprocal_rank_fusion
from app.services.okf_service import OKF_STORAGE_FILE, entity_matches_triple
from app.services.sql_tool import get_database_schema, execute_sql_query
from app.services.jev_engine import get_jev_engine
from app.services.query_enhancer import get_query_enhancer
from langgraph.checkpoint.sqlite import SqliteSaver

# ==========================================
# 1. SUPERVISOR NODE (PARALLEL JEV ROUTER + QUERY ENHANCER)
# ==========================================
def supervisor_node(state: AgentState):
    messages = state.get("messages", [])
    raw_query = messages[-1].content if messages else ""
    history = messages[:-1] if len(messages) > 1 else []
    
    print(f"\n========================================================")
    print(f"[V8-SUPERVISOR] Ingesting Query: '{raw_query}' (History Turns: {len(history)})")
    
    schema_info = get_database_schema()
    
    # Provider selection with Ollama support & automatic fallback
    enhancer_provider = state.get("enhancer_provider") or state.get("decision_provider") or "ollama"
    decision_provider = state.get("decision_provider", "ollama")
    decision_model = state.get("decision_model", "llama3.2:3b")
    
    # Prepare contextual anchor for JEV primitive intent evaluation
    jev_input_query = raw_query
    if history:
        jev_input_query = f"{raw_query}\n(Recent Chat Context: {history[-1].content[:250]})"

    def _execute_query_enhancer():
        enhancer = get_query_enhancer(provider=enhancer_provider)
        return enhancer.enhance(raw_query, messages=history)

    def _execute_jev_classifier():
        jev_engine = get_jev_engine(provider=decision_provider, model=decision_model)
        return jev_engine.classify_intent(jev_input_query, schema_info)

    # ⚡ CONCURRENT EXECUTION: JEV ROUTER & QUERY ENHANCER IN ASYNC PARALLEL ⚡
    print(f"[V8-SUPERVISOR] [PARALLEL-DISPATCH] Launching 2 concurrent instances:")
    print(f"  -> Instance 1: Query Enhancer ({enhancer_provider.upper()})")
    print(f"  -> Instance 2: JEV True/False Router ({decision_provider.upper()} / {decision_model})")
    
    with ThreadPoolExecutor(max_workers=2) as executor:
        enhancer_future = executor.submit(_execute_query_enhancer)
        jev_future = executor.submit(_execute_jev_classifier)
        
        try:
            enhanced_plan = enhancer_future.result(timeout=10.0)
        except Exception as e:
            print(f"[V8-SUPERVISOR] [WARN] Query Enhancer timed out or failed ({e}). Using raw query fallback.")
            from app.services.query_enhancer import EnhancedQueryPlan
            enhanced_plan = EnhancedQueryPlan(
                standalone_query=raw_query,
                search_queries=[raw_query],
                entities=[],
                is_follow_up=False,
                intent="factual_qa"
            )

        try:
            jev_plan = jev_future.result(timeout=10.0)
        except Exception as e:
            print(f"[V8-SUPERVISOR] [WARN] JEV classifier timed out or failed ({e}). Using safe routing fallback.")
            jev_plan = {
                "needs_rag": True,
                "needs_okf": False,
                "needs_sql": False,
                "search_queries": [raw_query],
                "entities": [],
                "sql_query": ""
            }
        
    effective_query = enhanced_plan.standalone_query
    if enhanced_plan.is_follow_up:
        print(f"[V8-SUPERVISOR] [FOLLOW-UP-RESOLVED] '{raw_query}' -> '{effective_query}'")
    else:
        print(f"[V8-SUPERVISOR] Standalone Query: '{effective_query}'")

    print(f"[V8-SUPERVISOR] JEV Decisions -> RAG: {jev_plan.get('needs_rag')} | OKF: {jev_plan.get('needs_okf')} | SQL: {jev_plan.get('needs_sql')}")
    if jev_plan.get("sql_query"):
        print(f"[V8-SUPERVISOR] SQL Target: {jev_plan.get('sql_query')}")

    # Combine decomposed queries and entities from both parallel instances
    combined_queries = list(dict.fromkeys(
        (enhanced_plan.search_queries or []) + 
        (jev_plan.get("search_queries") or []) + 
        [effective_query]
    ))
    combined_entities = list(dict.fromkeys(
        (enhanced_plan.entities or []) + 
        (jev_plan.get("entities") or [])
    ))
    
    print(f"[V8-SUPERVISOR] Search Targets: {combined_queries}")
    print(f"========================================================")
    
    return {
        "enhanced_query": effective_query,
        "is_follow_up": enhanced_plan.is_follow_up,
        "needs_rag": jev_plan.get("needs_rag", True),
        "needs_okf": jev_plan.get("needs_okf", False),
        "needs_sql": jev_plan.get("needs_sql", False),
        "search_queries": combined_queries,
        "entities": combined_entities,
        "sql_query": jev_plan.get("sql_query", ""),
        "context_blocks": ["__RESET__"]  # Flushes context blocks from previous conversational turns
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
    query = state["messages"][-1].content.lower()
    has_docs = len(state.get("document_names", [])) > 0
    explicit_doc_mention = any(word in query for word in ["document", "pdf", "file", "report", "text", "context", "notes", "policy", "review"])
    
    if needs_sql and not has_docs and not explicit_doc_mention:
        print("[V8-ROUTER] Smart Override: Pure DB/analytical query detected. Suppressing RAG & OKF.")
        needs_rag = False
        needs_okf = False

    # Strictly obey user switches: if disabled by user, NEVER execute that agent
    if needs_rag and state.get("use_rag", True):
        active_agents.append("rag_agent")
    if needs_okf and state.get("use_okf", True):
        active_agents.append("okf_agent")
    if needs_sql:
        active_agents.append("sql_agent")
        
    # If no specialist agent is required or permitted, route directly to synthesizer
    if not active_agents:
        print("[V8-ROUTER] Conversational turn: No specialist agents selected. Routing directly to synthesizer.")
        return ["synthesizer"]
        
    print(f"[V8-ROUTER] Launching parallel execution across: {active_agents}")
    return active_agents

# ==========================================
# 4. THE PARALLEL AGENTS (MULTI-TENANT ISOLATED)
# ==========================================

def okf_agent(state: AgentState):
    user_id = state.get("user_id")
    requested_docs = state.get("document_names", [])
    entities = state.get("entities", [])
    print(f"\n[OKF-AGENT] Searching Knowledge Graph for entities: {entities}...")
    
    # Resolve authorized documents owned by this user
    user_doc_names = []
    if user_id:
        try:
            from app.core.db import get_db_session, DocumentModel
            with get_db_session() as session:
                user_records = session.query(DocumentModel).filter(
                    DocumentModel.user_id == user_id,
                    DocumentModel.status == "INDEXED"
                ).all()
                user_doc_names = [d.filename for d in user_records]
        except Exception:
            pass

    if requested_docs and user_id:
        docs_to_search = [d for d in requested_docs if d in user_doc_names]
    elif requested_docs:
        docs_to_search = requested_docs
    else:
        docs_to_search = user_doc_names

    okf_triples = []
    if os.path.exists(OKF_STORAGE_FILE) and docs_to_search:
        with open(OKF_STORAGE_FILE, "r", encoding="utf-8") as f:
            graph = json.load(f)
            for doc in docs_to_search:
                if doc in graph:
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
        print(f"[OKF-AGENT] Found {len(okf_triples)} facts.")
        return {"context_blocks": ["--- VERIFIED KNOWLEDGE GRAPH FACTS ---\n" + "\n".join(okf_triples)]}
    
    print("[OKF-AGENT] No facts found.")
    return {"context_blocks": []}

def rag_agent(state: AgentState):
    print(f"\n[RAG-AGENT] Executing Multi-Tenant Hybrid Vector + BM25 Search...")
    user_id = state.get("user_id")
    requested_docs = state.get("document_names", [])
    queries = state.get("search_queries") or [state["messages"][-1].content]
    
    # ⚡ MULTI-TENANCY ISOLATION ⚡
    # 1. Resolve authorized documents owned by this user
    user_doc_names = []
    if user_id:
        try:
            from app.core.db import get_db_session, DocumentModel
            with get_db_session() as session:
                user_records = session.query(DocumentModel).filter(
                    DocumentModel.user_id == user_id,
                    DocumentModel.status == "INDEXED"
                ).all()
                user_doc_names = [d.filename for d in user_records]
        except Exception as dbe:
            print(f"[RAG-AGENT] [WARN] Could not load user documents from DB: {dbe}")
            
    # If the user specified document names, enforce that they can ONLY search their own documents
    if requested_docs and user_id:
        effective_docs = [d for d in requested_docs if d in user_doc_names]
        if not effective_docs:
            print(f"[RAG-AGENT] [SECURITY] User '{user_id}' requested foreign documents {requested_docs}. Suppressed.")
    elif requested_docs:
        effective_docs = requested_docs
    else:
        effective_docs = user_doc_names
        
    vector_store = get_vector_store()
    all_dense, all_sparse = [], []
    
    # Vault BM25 Prep - Scoped strictly to this user's authorized documents
    vault_chunks, vault_bm25 = [], None
    vault_files = [f"{os.path.splitext(doc)[0].replace(' ', '_')}.md" for doc in effective_docs]
    
    for v_file in vault_files:
        vault_path = os.path.join("okf_vault", v_file)
        if os.path.exists(vault_path):
            try:
                from langchain_text_splitters import MarkdownTextSplitter
                from langchain_core.documents import Document as LCDoc
                with open(vault_path, "r", encoding="utf-8") as vf:
                    vault_text = vf.read()
                splitter = MarkdownTextSplitter(chunk_size=1200, chunk_overlap=200)
                vault_chunks.extend([
                    LCDoc(page_content=c, metadata={"document_name": v_file.replace(".md", ""), "chunk_id": i}) 
                    for i, c in enumerate(splitter.split_text(vault_text))
                ])
            except Exception:
                pass
                
    if vault_chunks:
        vault_bm25 = BM25Retriever.from_documents(vault_chunks)
        vault_bm25.k = 10
        print(f"[RAG-AGENT] [BM25-INDEX] Loaded Tenant BM25 Index ({len(vault_chunks)} chunks across {len(vault_files)} docs)")

    for q in queries:
        search_kwargs = {"k": 10}
        corpus_kwargs = {"k": 50}
        
        # Mandatory server-generated tenant filters
        if user_id:
            if effective_docs:
                if len(effective_docs) > 1:
                    filter_dict = {"user_id": user_id, "document_name": {"$in": effective_docs}}
                else:
                    filter_dict = {"user_id": user_id, "document_name": effective_docs[0]}
            else:
                filter_dict = {"user_id": user_id}
            search_kwargs["filter"] = filter_dict
            corpus_kwargs["filter"] = filter_dict
        elif effective_docs:
            if len(effective_docs) > 1:
                filter_dict = {"document_name": {"$in": effective_docs}}
            else:
                filter_dict = {"document_name": effective_docs[0]}
            search_kwargs["filter"] = filter_dict
            corpus_kwargs["filter"] = filter_dict
                
        try:
            all_dense.extend(vector_store.as_retriever(search_kwargs=search_kwargs).invoke(q))
        except Exception as ve:
            print(f"[RAG-AGENT] [WARN] Dense vector search note: {ve}")
            
        if vault_bm25:
            all_sparse.extend(vault_bm25.invoke(q))
        elif effective_docs:
            try:
                corpus_docs = vector_store.similarity_search(query=q, **corpus_kwargs)
                if corpus_docs:
                    bm25_retriever = BM25Retriever.from_documents(corpus_docs)
                    bm25_retriever.k = 10
                    all_sparse.extend(bm25_retriever.invoke(q))
            except Exception:
                pass

    fused_docs = reciprocal_rank_fusion(all_dense, all_sparse)
    rerank_query = state.get("enhanced_query") or state["messages"][-1].content
    best_docs, top_scores = rerank_documents_with_scores(query=rerank_query, documents=fused_docs, top_n=3)
    
    rag_text = [
        f"[Page {doc.metadata.get('page', doc.metadata.get('chunk_id', '?'))} | Rerank Score: {doc.metadata.get('reranker_score', 0.0):.3f}]: {doc.page_content}" 
        for doc in best_docs
    ]
        
    if rag_text:
        avg_score = (sum(top_scores) / len(top_scores)) if top_scores else 0.0
        print(f"[RAG-AGENT] Found {len(rag_text)} semantic documents (Avg Reranker Logit: {avg_score:.3f}).")
        score_header = f"[RERANKER_SCORES: {json.dumps(top_scores)}]\n"
        return {"context_blocks": [score_header + "--- RETRIEVED DOCUMENT TEXT ---\n" + "\n\n".join(rag_text)]}
    
    print("[RAG-AGENT] No documents found.")
    return {"context_blocks": []}

def sql_agent(state: AgentState):
    print(f"\n[SQL-AGENT] Data Analyst Mode Executing...")
    
    query = state.get("enhanced_query") or state["messages"][-1].content
    provider = state.get("llm_provider", "groq")
    
    from app.services.data_analyst import DataAnalystAgent
    analyst = DataAnalystAgent(provider=provider)
    
    analysis_result = analyst.analyze(query)
    print(f"[SQL-AGENT] Analysis execution complete.")
    
    return {"context_blocks": [analysis_result]}

# ==========================================
# 5. CONTEXT BUDGETING & THE SYNTHESIZER
# ==========================================
MAX_CONTEXT_TOKENS = 3500

def budget_context_blocks(context_blocks: list, max_tokens: int = MAX_CONTEXT_TOKENS) -> tuple:
    """
    Intelligently budgets context blocks to preserve 100% answer quality while enforcing strict token limits.
    - Priority 1: SQL Data Analysis (pure facts & calculations)
    - Priority 2: Verified Knowledge Graph Triples (factual relationships)
    - Priority 3: Ranked Document text chunks (ordered by cross-encoder score)
    Returns: (budgeted_context, reranker_scores, tool_success, tokens_used)
    """
    import re
    if not context_blocks:
        return "", [], True, 0

    sql_blocks = []
    kg_blocks = []
    doc_blocks = []
    other_blocks = []
    reranker_scores = []
    tool_success = True

    for block in context_blocks:
        if "DATA ANALYSIS RESULTS" in block or "SQL EXECUTION" in block:
            if "Failed to generate a working analysis script" in block or "EXECUTION ERROR" in block:
                tool_success = False
            sql_blocks.append(block)
        elif "VERIFIED KNOWLEDGE GRAPH FACTS" in block:
            kg_blocks.append(block)
        elif "RETRIEVED DOCUMENT TEXT" in block:
            if "[RERANKER_SCORES:" in block:
                try:
                    score_part = block.split("[RERANKER_SCORES:")[1].split("]")[0]
                    reranker_scores = json.loads(score_part)
                except Exception:
                    pass
                clean_block = re.sub(r'\[RERANKER_SCORES:.*?\]\n?', '', block)
                doc_blocks.append(clean_block)
            else:
                doc_blocks.append(block)
        else:
            other_blocks.append(block)

    # High-priority blocks (SQL + KG) are always preserved
    chosen_blocks = sql_blocks + kg_blocks + other_blocks
    current_tokens = sum(len(b) // 4 for b in chosen_blocks)
    remaining_tokens = max(0, max_tokens - current_tokens)

    # Documents are budgeted by individual chunk ranking
    for doc_block in doc_blocks:
        block_tokens = len(doc_block) // 4
        if block_tokens <= remaining_tokens:
            chosen_blocks.append(doc_block)
            current_tokens += block_tokens
            remaining_tokens -= block_tokens
        else:
            lines = doc_block.split("\n\n[Page ")
            header = lines[0]
            chunks = ["[Page " + l for l in lines[1:]] if len(lines) > 1 else [doc_block]
            
            retained = []
            for chunk in chunks:
                c_tok = len(chunk) // 4
                if c_tok <= remaining_tokens:
                    retained.append(chunk)
                    remaining_tokens -= c_tok
                    current_tokens += c_tok
                else:
                    break
            if retained:
                chosen_blocks.append(header + "\n\n" + "\n\n".join(retained))

    final_context = "\n\n".join(chosen_blocks).strip()
    total_tokens = len(final_context) // 4
    return final_context, reranker_scores, tool_success, total_tokens

def synthesizer_node(state: AgentState):
    print(f"\n========================================================")
    print(f"[V8-SYNTHESIZER] Compiling insights with intelligent token budgeting...")
    
    context_blocks = state.get("context_blocks", [])
    final_context, reranker_scores, tool_success, tokens_used = budget_context_blocks(context_blocks, max_tokens=MAX_CONTEXT_TOKENS)
    
    usage_pct = round((tokens_used / MAX_CONTEXT_TOKENS) * 100, 1)
    print(f"[CONTEXT-BUDGET] [BUDGET] Context Budget: {tokens_used} / {MAX_CONTEXT_TOKENS} tokens ({usage_pct}% used) | Characters: {len(final_context)}")
    print(f"========================================================\n")
    
    llm = get_llm(state.get("llm_provider", "groq"), max_tokens=2048)
    prompt = f"""
    {state.get('system_prompt', 'You are a highly accurate enterprise assistant.')}
    Answer using ONLY the context provided by the parallel expert agents below.
    
    CRITICAL INSTRUCTION: Synthesize the data logically. Cite whether it came from the Knowledge Graph, the Documents, or the Database SQL results.
    
    CONTEXT: 
    {final_context}
    """
    
    MAX_HISTORY_MESSAGES = 6
    history_messages = state.get("messages", [])
    if len(history_messages) > MAX_HISTORY_MESSAGES:
        active_messages = history_messages[-MAX_HISTORY_MESSAGES:]
    else:
        active_messages = history_messages
        
    messages = [SystemMessage(content=prompt)] + active_messages
    response = llm.invoke(messages)
    
    return {
        "messages": [response], 
        "context": final_context,
        "reranker_scores": reranker_scores,
        "tool_success": tool_success,
        "context_tokens_used": tokens_used
    }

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

# Dynamic Parallel Routing (Includes synthesizer direct edge for conversational turns)
v8_workflow.add_conditional_edges("supervisor", route_agents, ["rag_agent", "okf_agent", "sql_agent", "synthesizer"])

# All Agents converge on Synthesizer
v8_workflow.add_edge("rag_agent", "synthesizer")
v8_workflow.add_edge("okf_agent", "synthesizer")
v8_workflow.add_edge("sql_agent", "synthesizer")

v8_workflow.add_edge("synthesizer", END)

db_conn = sqlite3.connect("memory.db", check_same_thread=False)
memory = SqliteSaver(db_conn)
v8_app = v8_workflow.compile(checkpointer=memory)
