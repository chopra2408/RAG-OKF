from fastapi import APIRouter, UploadFile, File, BackgroundTasks, HTTPException, status
from typing import List, Annotated
from app.models.schemas import ChatRequest, UserCreate, ThreadCreate
from langchain_core.messages import HumanMessage
from app.graphs.v0_chat import v0_app
from app.graphs.v1_rag import v1_app
from app.graphs.v2_advanced_rag import v2_app 
from app.graphs.v3_hybrid_rag import v3_app
from app.graphs.v4_agentic_rag import v4_app
from app.graphs.v5_self_correcting_rag import v5_app
from app.graphs.v6_okf_rag import v6_app
from app.graphs.v7_master_rag import v7_app
from app.graphs.v8_orchestrator import v8_app
from app.services.document import process_document, process_images
from app.services.vector_store import index_documents
import os
import shutil
import uuid
import sqlite3
from app.services.okf_service import extract_okf_from_text
from app.core.db import get_db_connection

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
    user_id = str(uuid.uuid4())
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute(
            "INSERT INTO users (id, username, long_term_context) VALUES (?, ?, ?)", 
            (user_id, request.username, "")
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        raise HTTPException(status_code=400, detail="Username already exists")
        
    conn.close()
    return {"message": "User created", "user_id": user_id, "username": request.username}

# --- 2. CREATE THREAD API ---
@router.post("/threads")
async def create_thread(request: ThreadCreate):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Verify user exists
    cursor.execute("SELECT id FROM users WHERE id = ?", (request.user_id,))
    if not cursor.fetchone():
        conn.close()
        raise HTTPException(status_code=404, detail="User not found")
        
    thread_id = str(uuid.uuid4())
    
    cursor.execute(
        "INSERT INTO threads (id, user_id, title) VALUES (?, ?, ?)", 
        (thread_id, request.user_id, request.title)
    )
    conn.commit()
    conn.close()
    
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

@router.post("/chat")
async def chat(request: ChatRequest):
    # 1. FETCH THE SMART MEMORY FROM SQL
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT u.long_term_context 
        FROM threads t 
        JOIN users u ON t.user_id = u.id 
        WHERE t.id = ? AND t.user_id = ?
    """, (request.thread_id, request.user_id))
    
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        raise HTTPException(status_code=404, detail="Thread not found or does not belong to this user.")
        
    long_term_context = row["long_term_context"]
    
    # 2. INJECT SMART MEMORY INTO PROMPT
    augmented_system_prompt = request.system_prompt
    if long_term_context:
        augmented_system_prompt += f"\n\n[USER PROFILE FACTS]: {long_term_context}"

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
        "document_name": doc_name_str,
        "document_names": doc_names_list,
        "llm_provider": request.llm_provider,
        "decision_provider": request.decision_provider,
        "decision_model": request.decision_model if request.decision_model else ("qwen2:1.5b" if request.decision_provider == "ollama" else "openai/gpt-oss-20b"),
        "use_rag": request.use_rag,
        "use_okf": request.use_okf
    }
    
    config = {"configurable": {"thread_id": request.thread_id}}
    
    # ⚡ 1. MASTER V8 (True Parallel Multi-Agent Orchestrator) ⚡
    if request.rag_version == "v8":
        print(f"\n>>> ROUTING TO V8 MULTI-AGENT ORCHESTRATOR (Thread: {request.thread_id}) <<<")
        result = v8_app.invoke(state, config=config)

    # ⚡ 2. MASTER V7 (Handles Chat, RAG, and OKF with Memory) ⚡
    elif request.rag_version == "v7":
        print(f"\n>>> ROUTING TO V7 MASTER ORCHESTRATOR (Thread: {request.thread_id}) <<<")
        result = v7_app.invoke(state, config=config)

    # ⚡ 2. LEGACY RAG VERSIONS (Only if RAG or OKF is requested) ⚡
    elif request.use_rag or request.use_okf:
        if request.rag_version == "v6":
            print("\n>>> ROUTING TO V6 KNOWLEDGE GRAPH (OKF) RAG <<<")
            result = v6_app.invoke(state, config=config)
        elif request.rag_version == "v5":
            print("\n>>> ROUTING TO V5 SELF-CORRECTING AGENTIC RAG <<<")
            state["generation_retries"] = 0
            result = v5_app.invoke(state, config=config)
        elif request.rag_version == "v4":
            print("\n>>> ROUTING TO V4 AGENTIC RAG <<<")
            result = v4_app.invoke(state, config=config)
        elif request.rag_version == "v3":
            print("\n>>> ROUTING TO V3 HYBRID FUSION RAG <<<")
            result = v3_app.invoke(state, config=config)
        elif request.rag_version == "v2":
            print("\n>>> ROUTING TO V2 ADVANCED CROSS-ENCODER RAG <<<")
            result = v2_app.invoke(state, config=config)
        else:
            print("\n>>> ROUTING TO V1 BASIC RAG <<<")
            result = v1_app.invoke(state, config=config)
            
    # ⚡ 3. STATELESS V0 CHAT (Fallback) ⚡
    else:
        print("\n>>> ROUTING TO V0 BASIC CHAT <<<")
        result = v0_app.invoke(state, config=config)
        
    ai_message = result["messages"][-1].content
    return {"reply": ai_message}
