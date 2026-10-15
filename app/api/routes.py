from fastapi import APIRouter, UploadFile, File, BackgroundTasks, HTTPException, status
from typing import List, Annotated
from app.models.schemas import (
    ChatRequest, UserCreate, ThreadCreate, ChatResponse, 
    ObservabilityMetrics, TokenMetrics, AlgorithmicEval, EvalRequest, EvalResponse
)
from langchain_core.messages import HumanMessage
import time
from app.services.memory_profiler import extract_and_save_memory, get_user_memories
from app.services.eval_service import evaluate_rag_response, compute_algorithmic_eval
from app.services.document import process_document, process_images
from app.services.vector_store import index_documents
import os
import shutil
import uuid
from app.services.okf_service import extract_okf_from_text
from app.core.db import get_db_session, UserModel, ThreadModel
from sqlalchemy.exc import IntegrityError

# ========================================================
# LAZY GRAPH REGISTRY (Eliminates Cold Start Bottleneck)
# ========================================================
# Only compile and load the graph version that is actually requested.
_GRAPH_REGISTRY = {}

def get_graph_app(version: str = "v8"):
    v = (version or "v8").lower()
    if v in _GRAPH_REGISTRY:
        return _GRAPH_REGISTRY[v]

    if v == "v8":
        print("[GRAPH-LOADER] [INIT] Loading V8 Orchestrator Graph on demand...")
        from app.graphs.v8_orchestrator import v8_app
        _GRAPH_REGISTRY["v8"] = v8_app
    elif v == "v7":
        print("[GRAPH-LOADER] [INIT] Loading V7 Master Graph on demand...")
        from app.graphs.v7_master_rag import v7_app
        _GRAPH_REGISTRY["v7"] = v7_app
    elif v == "v6":
        from app.graphs.v6_okf_rag import v6_app
        _GRAPH_REGISTRY["v6"] = v6_app
    elif v == "v5":
        from app.graphs.v5_self_correcting_rag import v5_app
        _GRAPH_REGISTRY["v5"] = v5_app
    elif v == "v4":
        from app.graphs.v4_agentic_rag import v4_app
        _GRAPH_REGISTRY["v4"] = v4_app
    elif v == "v3":
        from app.graphs.v3_hybrid_rag import v3_app
        _GRAPH_REGISTRY["v3"] = v3_app
    elif v == "v2":
        from app.graphs.v2_advanced_rag import v2_app
        _GRAPH_REGISTRY["v2"] = v2_app
    elif v == "v1":
        from app.graphs.v1_rag import v1_app
        _GRAPH_REGISTRY["v1"] = v1_app
    elif v == "v0":
        from app.graphs.v0_chat import v0_app
        _GRAPH_REGISTRY["v0"] = v0_app
    else:
        print(f"[GRAPH-LOADER] [WARN] Unknown version '{version}', defaulting to V8...")
        from app.graphs.v8_orchestrator import v8_app
        _GRAPH_REGISTRY["v8"] = v8_app
        return _GRAPH_REGISTRY["v8"]

    return _GRAPH_REGISTRY[v]

router = APIRouter()

UPLOAD_DIR = os.path.abspath("uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

def _safe_filename(filename: str | None) -> str:
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A filename is required.",
        )

    safe_name = os.path.basename(filename).strip()
    if not safe_name or safe_name in {".", ".."}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename provided.",
        )

    return safe_name

def process_and_index(file_path: str, filename: str):
    try:
        print(f"--- STARTING INGESTION FOR {filename} ---")

        # ⚡ USE THE NEW UNIVERSAL PARSERS ⚡
        text_chunks = process_document(file_path)
        image_chunks = process_images(file_path)
        all_chunks = text_chunks + image_chunks

        if not all_chunks:
            print(f"WARNING: Could not extract any text or images from {filename}.")
            return

        # 1. PUSH TO PINECONE
        index_documents(all_chunks)
        
        # ⚡ 2. THE NEW TRUE OKF VAULT (MARKDOWN WITH YAML) ⚡
        from app.services.okf_service import generate_markdown_vault
        # Reconstruct the full text from the chunk contents
        full_document_text = "\n\n".join([chunk.page_content for chunk in all_chunks])
        generate_markdown_vault(full_document_text, filename)
        
        # 3. PUSH TO OKF KNOWLEDGE GRAPH (LEGACY JSON, KEPT FOR V6 & V7)
        print("\n--- STARTING OKF KNOWLEDGE EXTRACTION (JSON) ---")
        for chunk in text_chunks[:5]: # keeping the 5-chunk limit for testing speed
            page = chunk.metadata.get("page", chunk.metadata.get("chunk_id", 0))
            extract_okf_from_text(chunk.page_content[:500], filename, page)

        print(f"--- SUCCESSFULLY INDEXED {filename} ---")
        
    except Exception as exc:
        import traceback
        print(f"ERROR indexing {filename}: {exc}")
        traceback.print_exc()

@router.post("/users")
async def create_user(request: UserCreate):
    with get_db_session() as session:
        user_id = str(uuid.uuid4())
        user = UserModel(id=user_id, username=request.username, long_term_context="")
        try:
            session.add(user)
            session.commit()
            print(f"[ORM] [USER] Created new user: '{request.username}' (ID: {user_id})")
            return {"message": "User created", "user_id": user_id, "username": request.username}
        except IntegrityError:
            session.rollback()
            raise HTTPException(status_code=400, detail="Username already exists")

# --- 2. CREATE THREAD API ---
@router.post("/threads")
async def create_thread(request: ThreadCreate):
    with get_db_session() as session:
        user = session.query(UserModel).filter(UserModel.id == request.user_id).first()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
            
        thread_id = str(uuid.uuid4())
        thread = ThreadModel(id=thread_id, user_id=request.user_id, title=request.title)
        session.add(thread)
        session.commit()
        print(f"[ORM] [THREAD] Created new thread: '{thread_id}' for user: '{user.username}'")
        return {"message": "Thread created", "thread_id": thread_id}

@router.post("/upload")
async def upload_document(
    files: List[UploadFile] = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks()
):
    """Saves the uploaded files and triggers background indexing for each."""
    results = []
    
    for file in files:
        safe_filename = _safe_filename(file.filename)
        file_path = os.path.join(UPLOAD_DIR, safe_filename)

        if os.path.exists(file_path):
            results.append({
                "message": f"{safe_filename} has already been uploaded and processed.",
                "file_path": f"/static/{safe_filename}",
                "filename": safe_filename,
            })
            continue

        try:
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Could not save uploaded file {safe_filename}: {exc}",
            ) from exc

        background_tasks.add_task(process_and_index, file_path, safe_filename)
        results.append({
            "message": "File uploaded and indexing started in background.",
            "file_path": f"/static/{safe_filename}",
            "filename": safe_filename,
        })

    return {"results": results}

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, background_tasks: BackgroundTasks):
    start_time = time.time()
    
    # 1. FETCH THE SMART MEMORY FROM ORM (Auto-extracted facts)
    active_memories = get_user_memories(request.user_id)
    
    with get_db_session() as session:
        thread = session.query(ThreadModel).filter(
            ThreadModel.id == request.thread_id,
            ThreadModel.user_id == request.user_id
        ).first()
        
        if not thread:
            raise HTTPException(status_code=404, detail="Thread not found or does not belong to this user.")
            
        long_term_context = thread.user.long_term_context if thread.user and thread.user.long_term_context else ""
    
    # 2. INJECT SMART MEMORY INTO PROMPT
    augmented_system_prompt = request.system_prompt
    
    # Inject static thread context if it exists
    if long_term_context:
        augmented_system_prompt += f"\n\n[THREAD STATIC CONTEXT]: {long_term_context}"
        
    # Inject dynamic user profile memory
    if active_memories:
        facts_str = "\n".join([f"- {m}" for m in active_memories])
        augmented_system_prompt += f"\n\n[USER PROFILE FACTS]:\n{facts_str}"

    # Handle Union[str, List[str]] for document_name
    doc_name_str = None
    doc_names_list = []
    if isinstance(request.document_name, str):
        doc_name_str = request.document_name
        doc_names_list = [request.document_name]
    elif isinstance(request.document_name, list):
        doc_name_str = request.document_name[0] if request.document_name else None
        doc_names_list = request.document_name

    state = {
        "messages": [HumanMessage(content=request.query)],
        "system_prompt": augmented_system_prompt,
        "context": "",
        "context_blocks": [],
        "document_name": doc_name_str,
        "document_names": doc_names_list,
        "llm_provider": request.llm_provider,
        "decision_provider": request.decision_provider,
        "decision_model": request.decision_model if request.decision_model else ("llama3.2:3b" if request.decision_provider == "ollama" else "openai/gpt-oss-20b"),
        "use_rag": request.use_rag,
        "use_okf": request.use_okf
    }
    
    config = {"configurable": {"thread_id": request.thread_id}}
    
    # ⚡ 1. MASTER V8 (True Parallel Multi-Agent Orchestrator - Default) ⚡
    target_version = (request.rag_version or "v8").lower()
    
    if target_version == "v8":
        print(f"\n>>> ROUTING TO V8 MULTI-AGENT ORCHESTRATOR (Thread: {request.thread_id}) <<<")
        graph_app = get_graph_app("v8")
        result = graph_app.invoke(state, config=config)

    # ⚡ 2. MASTER V7 (Handles Chat, RAG, and OKF with Memory) ⚡
    elif target_version == "v7":
        print(f"\n>>> ROUTING TO V7 MASTER ORCHESTRATOR (Thread: {request.thread_id}) <<<")
        graph_app = get_graph_app("v7")
        result = graph_app.invoke(state, config=config)

    # ⚡ 3. LEGACY RAG VERSIONS (Only if RAG or OKF is requested) ⚡
    elif request.use_rag or request.use_okf:
        print(f"\n>>> ROUTING TO {target_version.upper()} RAG <<<")
        if target_version == "v5":
            state["generation_retries"] = 0
        graph_app = get_graph_app(target_version)
        result = graph_app.invoke(state, config=config)
            
    # ⚡ 4. STATELESS V0 CHAT (Fallback) ⚡
    else:
        print("\n>>> ROUTING TO V0 BASIC CHAT <<<")
        graph_app = get_graph_app("v0")
        result = graph_app.invoke(state, config=config)
        
    end_time = time.time()
    latency_ms = round((end_time - start_time) * 1000, 2)
    
    # Extract AI message and context
    ai_message = result["messages"][-1]
    ai_content = ai_message.content
    retrieved_context = result.get("context", "")
    reranker_scores = result.get("reranker_scores", [])
    tool_success = result.get("tool_success", True)
    context_tokens_used = result.get("context_tokens_used", len(retrieved_context) // 4)
    
    # 1. TOKEN USAGE CALCULATION
    usage = getattr(ai_message, "usage_metadata", None)
    if usage and usage.get("input_tokens"):
        p_tokens = usage.get("input_tokens", 0)
        c_tokens = usage.get("output_tokens", 0)
        t_tokens = usage.get("total_tokens", p_tokens + c_tokens)
    else:
        # Accurate token estimation based on character ratio
        p_tokens = (len(augmented_system_prompt) + len(retrieved_context) + len(request.query)) // 4
        c_tokens = len(ai_content) // 4
        t_tokens = p_tokens + c_tokens
        
    cost_estimate = round((p_tokens * 0.0001 / 1000) + (c_tokens * 0.0002 / 1000), 6)
    context_limit = 3500
    budget_usage_pct = round((context_tokens_used / context_limit) * 100, 1)

    # 2. RUN ALGORITHMIC EVALUATION ENGINE (ZERO API CALLS, <10MS)
    algo_eval_data = compute_algorithmic_eval(
        query=request.query,
        context=retrieved_context,
        answer=ai_content,
        reranker_scores=reranker_scores,
        tool_success=tool_success
    )
    
    algo_eval = AlgorithmicEval(
        retrieval_confidence=algo_eval_data["retrieval_confidence"],
        factual_grounding=algo_eval_data["factual_grounding"],
        tool_integrity=algo_eval_data["tool_integrity"],
        composite_score=algo_eval_data["composite_score"],
        hallucination_risk=algo_eval_data["hallucination_risk"],
        eval_latency_ms=algo_eval_data["eval_latency_ms"]
    )
    
    # 3. RUN TIER-2 DEEP EVAL ONLY IF EXPLICITLY REQUESTED
    tier2_eval = None
    if getattr(request, "run_eval", False):
        print("[ROUTES] 🔍 Triggering Tier-2 Gemini Flash judge as requested...")
        tier2_eval = evaluate_rag_response(
            query=request.query,
            context=retrieved_context,
            answer=ai_content
        )

    # 4. PRINT OBSERVABILITY & TOKEN USAGE PER QUERY IN TERMINAL LOGS
    q_snippet = request.query if len(request.query) <= 60 else request.query[:57] + "..."
    print("\n" + "=" * 65)
    print("[QUERY OBSERVABILITY & TOKEN USAGE]")
    print("-" * 65)
    print(f"Query:                 '{q_snippet}'")
    print(f"Latency:               {latency_ms} ms")
    print(f"Prompt Tokens:         {p_tokens:,}")
    print(f"Completion Tokens:     {c_tokens:,}")
    print(f"Total Tokens:          {t_tokens:,}")
    print(f"Estimated Cost:        ${cost_estimate:.6f}")
    print(f"Context Budget:        {context_tokens_used} / {context_limit} tokens ({budget_usage_pct}% used)")
    print("-" * 65)
    print("[ALGORITHMIC EVALUATION METRICS (0 API TOKENS)]")
    print(f"Retrieval Confidence:  {algo_eval.retrieval_confidence:.3f} / 1.000 (Cross-Encoder)")
    print(f"Factual Grounding:     {algo_eval.factual_grounding:.3f} / 1.000 ({algo_eval.hallucination_risk})")
    print(f"Tool Integrity:        {algo_eval.tool_integrity:.3f} / 1.000")
    print(f"Composite Score:       {algo_eval.composite_score:.1f} / 10.0")
    print(f"Eval Latency:          {algo_eval.eval_latency_ms} ms")
    print("=" * 65 + "\n")

    token_metrics = TokenMetrics(
        prompt_tokens=p_tokens,
        completion_tokens=c_tokens,
        total_tokens=t_tokens,
        estimated_cost_usd=cost_estimate,
        context_tokens=context_tokens_used,
        context_budget_limit=context_limit,
        budget_usage_percent=budget_usage_pct
    )
    
    metrics = ObservabilityMetrics(
        latency_ms=latency_ms,
        tokens=token_metrics,
        agents_executed=[request.rag_version or "v8"],
        algorithmic_eval=algo_eval,
        tier2_eval=tier2_eval
    )
    
    # Trigger background memory profiler
    background_tasks.add_task(
        extract_and_save_memory, 
        request.user_id, 
        request.query, 
        ai_content
    )
    
    return ChatResponse(
        reply=ai_content,
        context=retrieved_context,
        metrics=metrics,
        active_memories=active_memories if active_memories else None
    )

@router.post("/eval", response_model=EvalResponse)
def evaluate_rag(request: EvalRequest):
    """
    Independent API endpoint to evaluate Faithfulness, Answer Relevance, and Context Precision.
    Uses Gemini 2.5 Flash as an LLM judge.
    """
    return evaluate_rag_response(
        query=request.query, 
        context=request.context, 
        answer=request.answer
    )
