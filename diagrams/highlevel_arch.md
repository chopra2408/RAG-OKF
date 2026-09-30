```mermaid
flowchart TD
    subgraph ClientLayer ["1. Client & API Gateway Layer"]
        Client["Client / Swagger UI / Webhook"]
        Gateway["FastAPI Gateway (Routes, CORS, Validation)"]
        Client -->|HTTP Requests| Gateway
    end

    subgraph Entrypoints ["2. API Entrypoints"]
        UploadEP["POST /api/v1/upload"]
        ChatEP["POST /api/v1/chat"]
        UserEP["POST /api/v1/users"]
        ThreadEP["POST /api/v1/threads"]
        Gateway --> UploadEP
        Gateway --> ChatEP
        Gateway --> UserEP
        Gateway --> ThreadEP
    end

    subgraph CoreEngines ["3. Core Execution Engines"]
        IngestionEngine["Ingestion Engine (Parsers, OCR, Chunkers)"]
        CognitiveRouter["Cognitive Router (V0 through V7)"]
        UploadEP --> IngestionEngine
        ChatEP --> CognitiveRouter
    end

    subgraph StorageLayer ["4. Persistence & Storage Engines"]
        PineconeDB[("Pinecone Serverless DB<br/>Dense Vectors 1024-d")]
        BM25DB[("Local BM25 Engine<br/>Sparse Keyword Search")]
        OKFStore[("OKF Graph Store<br/>okf_knowledge_graph.json")]
        SqliteDB[("SQLite Database<br/>memory.db (Users, Threads, Checkpoints)")]
        DiskStorage[("Local File System<br/>/uploads Directory")]
    end

    subgraph ModelLayer ["5. Model & Provider Layer"]
        GroqLLM["Groq API<br/>Llama-3.1-8b-Instant"]
        GeminiVLM["Google GenAI API<br/>Gemini-1.5-Flash"]
        HFEmbed["HuggingFace Endpoint API<br/>BAAI/bge-m3"]
        TesseractOCR["Local Engine<br/>PyTesseract OCR"]
        CrossEncoder["Local Cache (~90MB)<br/>ms-marco-MiniLM-L-6-v2"]
    end

    IngestionEngine -->|Save Chunks| PineconeDB
    IngestionEngine -->|Save Triples| OKFStore
    IngestionEngine -->|Save Files| DiskStorage
    UserEP -->|Create Users| SqliteDB
    ThreadEP -->|Create Threads| SqliteDB

    CognitiveRouter -->|Query / Rerank| PineconeDB
    CognitiveRouter -->|Keyword Search| BM25DB
    CognitiveRouter -->|Query Triples| OKFStore
    CognitiveRouter -->|Read / Write State| SqliteDB

    IngestionEngine -.->|Embed| HFEmbed
    IngestionEngine -.->|Vision| GeminiVLM
    IngestionEngine -.->|OCR Fallback| TesseractOCR
    IngestionEngine -.->|Extract Facts| GroqLLM

    CognitiveRouter -.->|Analyze / Generate| GroqLLM
    CognitiveRouter -.->|Rerank Chunks| CrossEncoder```