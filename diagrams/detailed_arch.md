```mermaid
flowchart TD
    %% Upload Pipeline
    subgraph IngestionPipeline ["Document Ingestion Subsystem (Background Tasks)"]
        UploadFile["PDF File Uploaded"] --> SafeName["_safe_filename Sanitize"]
        SafeName --> Idempotent{"File Exists in /uploads?"}
        Idempotent -->|Yes| SkipUpload["Return 200 OK (Cached)"]
        Idempotent -->|No| SaveDisk["Save to /uploads Directory"]
        
        SaveDisk --> BgTask["FastAPI BackgroundTasks"]
        
        BgTask --> TextLane["Text Lane: PyMuPDF4LLM"]
        TextLane --> MarkdownText["Extract Clean Markdown (Tables Intact)"]
        MarkdownText --> SplitText["MarkdownTextSplitter (1200 / 200)"]
        SplitText --> TextChunks["Generate Text Document Chunks"]
        
        BgTask --> VisionLane["Visual Lane: PyMuPDF (fitz)"]
        VisionLane --> PageScan["Scan Page Properties"]
        PageScan --> SmartCheck{"Has Images / Drawings OR Scanned?"}
        SmartCheck -->|No| SkipVision["Skip Vision (Pure Text Page)"]
        SmartCheck -->|Yes| RenderPNG["Render Page to PNG (150 DPI)"]
        
        RenderPNG --> CircuitCheck{"Circuit Breaker Tripped?"}
        CircuitCheck -->|False| TryGemini["Invoke Gemini-1.5-Flash"]
        TryGemini -->|Success| VisionChunk["Generate Visual Document Chunk"]
        TryGemini -->|Fails / 403 / Limit| TripBreaker["Set api_broken = True"]
        
        TripBreaker --> LocalOCR["Fallback: PyTesseract OCR"]
        CircuitCheck -->|True| LocalOCR
        LocalOCR --> OCRChunk["Generate OCR Document Chunk"]
        
        TextChunks --> CombineChunks["Combine All Chunks (Text + Visuals)"]
        VisionChunk --> CombineChunks
        OCRChunk --> CombineChunks
        
        CombineChunks --> PineconeIngest["Embed via BAAI/bge-m3 & Upsert to Pinecone"]
        
        TextChunks --> OKFLoop["OKF Extraction Loop (Groq Llama-3.1)"]
        OKFLoop --> OKFSchema["Extract Subject-Predicate-Object Triples"]
        OKFSchema --> SaveOKF["Append to okf_knowledge_graph.json"]
    end

    %% Session and Memory
    subgraph MemorySubsystem ["Stateful Auth & Memory Subsystem (SQLite)"]
        UserReq["POST /api/v1/users"] --> CreateUser["INSERT INTO users (id, username, long_term_context)"]
        ThreadReq["POST /api/v1/threads"] --> CreateThread["INSERT INTO threads (id, user_id, title)"]
        
        CreateUser --> MemoryDB[("memory.db")]
        CreateThread --> MemoryDB
    end

    %% Chat Pipeline
    subgraph ChatPipeline ["Chat & Retrieval Subsystem"]
        ChatReq["POST /api/v1/chat"] --> AuthLookup["Query SQLite for User long_term_context"]
        MemoryDB -.->|Inject Facts| AuthLookup
        
        AuthLookup --> StateInit["Init AgentState + Bind thread_id"]
        StateInit --> RouterSwitch{"Router: rag_version & toggles"}
        
        RouterSwitch -->|rag_version == 'v7'| V7App["V7 Master Orchestrator (God Mode)"]
        RouterSwitch -->|rag_version == 'v6'| V6App["V6 Pure Knowledge Graph (OKF) RAG"]
        RouterSwitch -->|rag_version == 'v5'| V5App["V5 Self-Correcting RAG (Judge Loop)"]
        RouterSwitch -->|rag_version == 'v4'| V4App["V4 Multi-Query Agentic RAG"]
        RouterSwitch -->|rag_version == 'v3'| V3App["V3 Hybrid Search (BM25 + Dense + RRF)"]
        RouterSwitch -->|rag_version == 'v2'| V2App["V2 Dense Search + Cross-Encoder"]
        RouterSwitch -->|rag_version == 'v1'| V1App["V1 Naive Text RAG (k=10)"]
        RouterSwitch -->|All False| V0App["V0 Stateless / Basic Chat"]
        
        V7App --> CheckpointSave["SqliteSaver: Commit Messages to checkpoints table"]
        CheckpointSave --> ReturnResp["Return 200 OK { reply: ai_message }"]
    end```