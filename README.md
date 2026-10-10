# 🧠 RAG-OKF: Multi-Agent AI Orchestrator

> A full journey from a simple chat endpoint to a **true parallel multi-agent AI system** — built 100% free using LangGraph, FastAPI, Groq, Ollama, and Pinecone.

> ⚠️ **© All Rights Reserved.** This project and all its contents are the exclusive intellectual property of the author. Unauthorized copying, distribution, modification, or commercial use of any part of this codebase is strictly prohibited.

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Architecture: The Full V0→V8 Journey](#-architecture-the-full-v0v8-journey)
- [Version History](#-version-history)
  - [V0 — Bare Chat](#v0--bare-chat)
  - [V1 — Basic RAG](#v1--basic-rag)
  - [V2 — Advanced RAG + Reranker](#v2--advanced-rag--reranker)
  - [V3 — Hybrid Fusion RAG](#v3--hybrid-fusion-rag)
  - [V4 — Agentic Multi-Query RAG](#v4--agentic-multi-query-rag)
  - [V5 — Self-Correcting RAG (Judge Loop)](#v5--self-correcting-rag-judge-loop)
  - [V6 — OKF Knowledge Graph RAG](#v6--okf-knowledge-graph-rag)
  - [V7 — Master Orchestrator (RAG + OKF + SQL + Memory)](#v7--master-orchestrator-rag--okf--sql--memory)
  - [V8 — True Parallel Multi-Agent Orchestrator](#v8--true-parallel-multi-agent-orchestrator)
- [Quick Start](#-quick-start)
- [API Reference & Payloads](#-api-reference--payloads)
- [Uploading Documents](#-uploading-documents)
- [Environment Variables](#-environment-variables)
- [Project Structure](#-project-structure)
- [Extending the System](#-extending-the-system)
- [Tech Stack](#-tech-stack)

---

## 🌐 Overview

This project is a production-grade, **modular multi-agent RAG (Retrieval-Augmented Generation)** system. It was built iteratively from scratch, with each version adding a new layer of intelligence. The final V8 system uses **three parallel specialist agents** that each own a distinct knowledge domain:

| Agent | Data Domain | When It Runs |
|---|---|---|
| **Data Analyst** (Python Sandbox) | SQL tables, CSVs, statistical analysis | Pure math, counts, correlations, trends |
| **RAG Agent** | Unstructured docs — PDFs, reports, notes | Queries asking for documents, text, policies |
| **OKF Agent** | Knowledge-graph triples (entity → relation → entity) | Queries about specific entities and their relationships |

A fast **JEV (Just-Enough-Value) System-1 routing engine** decides which agents to wake up — and a **smart override heuristic** ensures that pure data queries never wastefully invoke the text-search agents.

---

## 🗺️ Architecture: The Full V0→V8 Journey

```
V0      V1        V2          V3            V4              V5                  V6          V7                      V8
────    ──────    ──────────  ──────────    ──────────────  ──────────────────  ──────────  ──────────────────────  ─────────────────────────────────
LLM     Retrieve  Retrieve    Dense +       Rewrite Query   Rewrite Query       Extract     Unified Analyzer         JEV Router (System-1 LLM)
Only    ──────→   Rerank      Sparse ──→    ──────────→     ──────────────→     Entities    ──────────────────→      ──────────────────────────────→
        Generate  Generate    RRF ──→       Multi-Query     Multi-Query ──→     ──────→     Master Retriever         Parallel Agents (in LangGraph):
                              Rerank ──→    Hybrid ──→      Hybrid ──────→      OKF Graph   (OKF + RAG + SQL)        ┌──── OKF Agent
                              Generate      Rerank ──→      Rerank ──────→      Generate    ──────────────────→      ├──── RAG Agent
                                            Generate        Generate ──────→                Generate                  └──── Data Analyst
                                                            Judge (Approve?)                                          ──→ Synthesizer
                                                            └──→ Retry(×3)
```

### V8 Detailed Flow

```
                          ┌─────────────────────────┐
                          │      USER QUERY          │
                          └─────────┬───────────────┘
                                    │
                          ┌─────────▼───────────────┐
                          │   V8 SUPERVISOR NODE     │
                          │  (JEV System-1 LLM)      │
                          │  Classifies intent:       │
                          │  needs_sql / needs_rag /  │
                          │  needs_okf               │
                          └─────────┬───────────────┘
                                    │
                          ┌─────────▼───────────────┐
                          │   SMART ROUTER           │
                          │  (route_agents heuristic)│
                          │  Suppresses RAG+OKF for  │
                          │  pure DB/math queries    │
                          └──────┬──────┬──────┬────┘
                                 │      │      │
                    ┌────────────▼┐  ┌──▼────┐ ┌▼──────────────┐
                    │  OKF Agent  │  │  RAG  │ │  Data Analyst  │
                    │  Knowledge  │  │ Agent │ │ (Python/Pandas │
                    │  Graph JSON │  │Vector │ │  Sandbox)      │
                    │  Traversal  │  │+ BM25 │ │                │
                    └────────────┬┘  └──┬────┘ └┬──────────────┘
                                 │      │       │
                          ┌──────▼──────▼───────▼──────┐
                          │         SYNTHESIZER          │
                          │  Fuses all context_blocks    │
                          │  into a single final answer  │
                          └──────────────────────────────┘
```

---

## 📜 Version History

### V0 — Bare Chat
**File:** `app/graphs/v0_chat.py`

The absolute baseline. A single LangGraph node that wraps an LLM call with a system prompt. No retrieval, no memory. Just a stateless chat endpoint.

**What's new:** LangGraph state machine, LLM factory abstraction.

**Flow:**
```
[User Query] → [LLM Node] → [Response]
```

---

### V1 — Basic RAG
**File:** `app/graphs/v1_rag.py`

Adds a vector store retrieval step before the LLM call. The LLM is now grounded — it can only answer from retrieved document chunks. Supports optional `document_name` filtering so you can pin the search to a specific uploaded PDF.

**What's new:** Pinecone vector retrieval, document-level filtering, citation rules in prompt.

**Flow:**
```
[Query] → [Retrieve Top-10 Chunks] → [Generate with Context]
```

---

### V2 — Advanced RAG + Reranker
**File:** `app/graphs/v2_advanced_rag.py`

Solves the precision problem of V1. Instead of fetching 10 chunks and hoping the right ones are in there, V2 fetches 40 candidates (broad net) and then runs a **Cross-Encoder reranker** to pick the best 5.

**What's new:** Broad-then-narrow retrieval (k=40 → rerank → k=5), `reranker.py` Cross-Encoder.

**Flow:**
```
[Query] → [Retrieve Top-40] → [Cross-Encoder Rerank → Top-5] → [Generate]
```

---

### V3 — Hybrid Fusion RAG
**File:** `app/graphs/v3_hybrid_rag.py`

Adds a second retrieval lane. **Dense retrieval** (vector embeddings = semantic meaning) is combined with **Sparse retrieval** (BM25 = exact keyword matching). Results from both are fused using **Reciprocal Rank Fusion (RRF)** before reranking.

**What's new:** BM25Retriever, `fusion.py` RRF algorithm, dual-lane retrieval (Dense + Sparse).

**Flow:**
```
[Query] → [Dense (Pinecone k=20) + Sparse (BM25 k=20)]
        → [RRF Fusion] → [Rerank → Top-5] → [Generate]
```

---

### V4 — Agentic Multi-Query RAG
**File:** `app/graphs/v4_agentic_rag.py`

Introduces the first true AI agent: a **Query Rewriter** that generates 3 optimized search queries (one keyword-focused, one semantic, one broad rephrasing). All 3 queries are blasted through the Hybrid Retrieval pipeline simultaneously, yielding a much richer candidate pool before fusion.

**What's new:** `rewrite_query` agent with Pydantic structured output, multi-query parallel blast, 3× larger candidate pool.

**Flow:**
```
[Query] → [Rewriter Agent → 3 Queries]
        → [Multi-Query Hybrid Search (Dense + Sparse for each)]
        → [RRF Fusion] → [Rerank] → [Generate]
```

---

### V5 — Self-Correcting RAG (Judge Loop)
**File:** `app/graphs/v5_self_correcting_rag.py`

Adds a **Judge Agent** that evaluates every generated answer for hallucinations, incorrect citation format, and off-topic responses. If the answer fails, it is sent back to the generator with structured feedback. The loop retries up to 3 times before releasing the best available answer.

**What's new:** `evaluate_answer` judge with Pydantic `EvaluationResult`, conditional edge loop (`route_evaluation`), retry counter in state.

**Flow:**
```
[Query] → [Rewrite] → [Retrieve] → [Generate]
                                        ↓
                               [Judge Evaluate]
                                 ↙          ↘
                          [APPROVED]     [REJECTED]
                               ↓           ↓ (up to 3×)
                          [Return]    [Generate again with feedback]
```

---

### V6 — OKF Knowledge Graph RAG
**File:** `app/graphs/v6_okf_rag.py`

Pivots away from vector retrieval entirely. Introduces the **Open Knowledge Framework (OKF)** — a JSON knowledge graph of entity-relationship triples extracted from uploaded documents. An **Entity Extractor** agent finds the key nouns in the user query and traverses the graph for exact factual matches.

**What's new:** `okf_knowledge_graph.json` storage, entity extraction agent, triple-traversal retrieval, `okf_service.py`.

**Flow:**
```
[Query] → [Entity Extractor] → [OKF Graph Traversal → Matching Triples] → [Generate]
```

---

### V7 — Master Orchestrator (RAG + OKF + SQL + Memory)
**File:** `app/graphs/v7_master_rag.py`

The first **unified orchestrator**. A single **Analyzer Agent** plans the entire retrieval strategy in one LLM call: generating search queries, extracting entities, and writing a SQL query — all at once. The **Master Retriever** then runs OKF, RAG (Hybrid), and SQL sequentially based on toggle flags. Adds **persistent thread memory** via SQLite checkpointing.

**What's new:** Unified `QueryAnalysis` planner, sequential RAG+OKF+SQL in one node, robust morphological entity matcher, `SqliteSaver` persistent memory, BM25 Full-Corpus Vault indexing from `okf_vault/*.md` files.

**Flow:**
```
[Query] → [Unified Analyzer (1 LLM call: queries + entities + SQL)]
        → [Master Retriever]
            ├── OKF Graph (if use_okf=True)
            ├── Hybrid RAG (if use_rag=True)
            └── SQL Executor (if SQL query generated)
        → [Fuse context_blocks] → [Generate]
```

---

### V8 — True Parallel Multi-Agent Orchestrator
**File:** `app/graphs/v8_orchestrator.py`

The most advanced version. Replaces the sequential V7 Master Retriever with **three independently running LangGraph nodes** that execute in true parallel. The JEV (Just-Enough-Value) **System-1 router** LLM classifies intent in one pass. A **smart override heuristic** ensures pure analytical queries never wastefully invoke the text-search agents, protecting against Groq's free-tier token limits.

**What's new:**
- `supervisor_node` with `JevEngine` System-1 classification.
- True **parallel execution** (LangGraph `add_conditional_edges` → multiple agents simultaneously).
- `DataAnalystAgent` with **Python Sandbox** — generates and executes Pandas/SQLite code at runtime.
- Smart override: `needs_sql=True` with no document mentions → auto-suppresses `needs_rag` and `needs_okf`.
- `context_blocks` list in state uses `Annotated[List[str], add]` so parallel agents can safely append concurrently.

**Flow:**
```
[Query]
   ↓
[JEV Supervisor] → classifies: needs_sql, needs_rag, needs_okf
   ↓
[Smart Router] → overrides RAG/OKF if it's a pure data query
   ↓ (parallel)
┌──────────┐  ┌──────────┐  ┌─────────────────────┐
│ OKF Agent│  │ RAG Agent│  │ Data Analyst Agent   │
│ (if OKF) │  │ (if RAG) │  │ (if SQL)             │
│ Traverses│  │ Hybrid   │  │ Generates Python code│
│ KG triples│ │ Vector + │  │ runs in subprocess   │
│          │  │ BM25     │  │ returns Pandas output│
└────┬─────┘  └────┬─────┘  └──────────┬──────────┘
     └─────────────┴────────────────────┘
                          ↓ (all append to context_blocks)
                   [Synthesizer Node]
                   Fuses all blocks → LLM generates final answer
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.ai/) installed with `qwen2:1.5b` pulled (for local JEV routing)
- A **Groq** free-tier API key (for cloud LLM)
- A **Pinecone** free-tier index (for vector storage)

### Installation

```bash
# 1. Clone the repo
git clone https://github.com/your-username/rag-okf.git
cd rag-okf

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate  # macOS/Linux

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Copy the example env and fill in your keys
copy .env.example .env
# (Edit .env with your GROQ_API_KEY, PINECONE_API_KEY, etc.)

# 5. Start the server
uvicorn main:app --reload
```

The API is now live at `http://127.0.0.1:8000`.
Interactive Swagger UI: `http://127.0.0.1:8000/docs`

---

## 📡 API Reference & Payloads

> **Base URL:** `http://127.0.0.1:8000/api/v1`

All chat requests go to **`POST /chat`**. The `rag_version` field selects the pipeline.

---

### Step 0: Create a User

```http
POST /api/v1/users
Content-Type: application/json

{
  "username": "john_doe"
}
```

**Response:**
```json
{
  "message": "User created",
  "user_id": "a1b2c3d4-...",
  "username": "john_doe"
}
```

---

### Step 1: Create a Thread

```http
POST /api/v1/threads
Content-Type: application/json

{
  "user_id": "a1b2c3d4-...",
  "title": "My Analysis Session"
}
```

**Response:**
```json
{
  "message": "Thread created",
  "thread_id": "e5f6g7h8-..."
}
```

---

### V0 — Bare Chat Payload

No retrieval. Just a stateless LLM conversation.

```json
{
  "query": "Explain the concept of entropy in thermodynamics.",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are a helpful physics tutor.",
  "use_rag": false,
  "use_okf": false,
  "rag_version": "v0",
  "llm_provider": "groq"
}
```

---

### V1 — Basic RAG Payload

Simple vector retrieval. Optionally pin to a specific uploaded document.

```json
{
  "query": "What were the key findings in Q3 2024?",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are an enterprise document analyst.",
  "use_rag": true,
  "use_okf": false,
  "rag_version": "v1",
  "llm_provider": "groq",
  "document_name": "Q3_Report_2024.pdf"
}
```

> **Tip:** Omit `document_name` to search across all uploaded documents.

---

### V2 — Advanced RAG + Reranker Payload

Same as V1 but with Cross-Encoder reranking for higher precision.

```json
{
  "query": "What were the key findings in Q3 2024?",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are a precise enterprise analyst. Always cite your sources.",
  "use_rag": true,
  "use_okf": false,
  "rag_version": "v2",
  "llm_provider": "groq",
  "document_name": "Q3_Report_2024.pdf"
}
```

---

### V3 — Hybrid Fusion RAG Payload

Dense + Sparse BM25 retrieval fused via RRF, then reranked. Best for queries with specific terminology.

```json
{
  "query": "What does the contract say about termination clauses?",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are a legal document assistant.",
  "use_rag": true,
  "use_okf": false,
  "rag_version": "v3",
  "llm_provider": "groq",
  "document_name": "Service_Agreement.pdf"
}
```

---

### V4 — Agentic Multi-Query RAG Payload

The LLM rewrites your query into 3 optimized variants before searching. Best for complex, multi-part questions.

```json
{
  "query": "What are the financial risks and opportunities mentioned for the upcoming fiscal year?",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are a senior financial analyst.",
  "use_rag": true,
  "use_okf": false,
  "rag_version": "v4",
  "llm_provider": "groq",
  "document_name": "Annual_Report_2024.pdf"
}
```

---

### V5 — Self-Correcting RAG Payload

Includes a Judge agent that retries (up to 3×) if the answer has hallucinations or wrong citation format.

```json
{
  "query": "Who signed the merger agreement and on what date?",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are a highly accurate legal document analyst. Always cite sources as (Source: filename, Page X).",
  "use_rag": true,
  "use_okf": false,
  "rag_version": "v5",
  "llm_provider": "groq",
  "document_name": "Merger_Agreement.pdf"
}
```

---

### V6 — OKF Knowledge Graph Payload

Uses the Knowledge Graph instead of vector search. Best for entity-relationship queries.

```json
{
  "query": "What is the relationship between the CEO and the Board of Directors?",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are a corporate structure analyst.",
  "use_rag": false,
  "use_okf": true,
  "rag_version": "v6",
  "llm_provider": "groq",
  "document_name": "Company_Profile.pdf"
}
```

---

### V7 — Master Orchestrator Payload

The unified sequential system. Toggle `use_rag` and `use_okf` independently. Automatically generates SQL for data queries. Has persistent conversation memory per thread.

**Pure Document Query (RAG only):**
```json
{
  "query": "Summarise the risk factors section of the annual report.",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are a precise document analyst. Cite all sources.",
  "use_rag": true,
  "use_okf": false,
  "rag_version": "v7",
  "llm_provider": "groq",
  "document_name": "Annual_Report_2024.pdf"
}
```

**Knowledge Graph Query (OKF only):**
```json
{
  "query": "What companies does TechCorp have partnerships with?",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are a corporate intelligence assistant.",
  "use_rag": false,
  "use_okf": true,
  "rag_version": "v7",
  "llm_provider": "groq",
  "document_name": "Company_Profile.pdf"
}
```

**Hybrid Document + KG Query:**
```json
{
  "query": "What do the financial reports say about the CEO's strategy?",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are a senior analyst combining structured and unstructured data.",
  "use_rag": true,
  "use_okf": true,
  "rag_version": "v7",
  "llm_provider": "groq",
  "document_name": "Annual_Report_2024.pdf"
}
```

**Data Analyst Mode (SQL auto-generated by V7):**
```json
{
  "query": "How many restaurants have an aggregate rating above 4.5?",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are a data analyst working with restaurant data.",
  "use_rag": false,
  "use_okf": false,
  "rag_version": "v7",
  "llm_provider": "groq"
}
```

---

### V8 — Parallel Multi-Agent Orchestrator Payload

The most powerful version. The JEV engine auto-decides which agents run. You just set your global toggles.

**Pure Data / Analytics (Smart Override: only Data Analyst runs):**
```json
{
  "query": "Calculate the Pearson correlation between Aggregate rating and Average Cost for two.",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are a senior data scientist.",
  "use_rag": true,
  "use_okf": true,
  "rag_version": "v8",
  "llm_provider": "groq",
  "decision_provider": "groq",
  "decision_model": "openai/gpt-oss-20b"
}
```

> **Note:** Even though `use_rag` and `use_okf` are `true`, the **Smart Override** detects no document words in the query and suppresses them automatically. Only the **Data Analyst** runs.

**Document Query (RAG Agent runs):**
```json
{
  "query": "What does the zomato report say about customer review trends?",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are a document analyst.",
  "use_rag": true,
  "use_okf": false,
  "rag_version": "v8",
  "llm_provider": "groq",
  "decision_provider": "groq",
  "document_name": "zomato_report.pdf"
}
```

**Hybrid: Data + Document (Data Analyst + RAG run in parallel):**
```json
{
  "query": "What does the audit report say about the top 3 outlier restaurants by cost that we identified in the dataset?",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are an enterprise intelligence analyst.",
  "use_rag": true,
  "use_okf": true,
  "rag_version": "v8",
  "llm_provider": "groq",
  "decision_provider": "groq",
  "document_name": "audit_report.pdf"
}
```

**Using local Ollama for JEV routing (free, no API key):**
```json
{
  "query": "Find the top 5 cuisines by average rating.",
  "thread_id": "e5f6g7h8-...",
  "user_id": "a1b2c3d4-...",
  "system_prompt": "You are a data analyst.",
  "use_rag": false,
  "use_okf": false,
  "rag_version": "v8",
  "llm_provider": "groq",
  "decision_provider": "ollama",
  "decision_model": "qwen2:1.5b"
}
```

---

## 📁 Uploading Documents

Upload one or more PDFs (or other document types) for indexing. The system automatically:
1. Extracts text chunks and pushes to Pinecone (for RAG).
2. Generates a Markdown vault file in `okf_vault/` (for BM25 full-corpus search).
3. Extracts OKF entity-relationship triples into `okf_knowledge_graph.json` (for OKF agent).

```http
POST /api/v1/upload
Content-Type: multipart/form-data

files: [your_file.pdf, another_file.pdf]
```

**Response:**
```json
{
  "results": [
    {
      "message": "File uploaded and indexing started in background.",
      "file_path": "/static/your_file.pdf",
      "filename": "your_file.pdf"
    }
  ]
}
```

> Once indexed, use `"document_name": "your_file.pdf"` in any chat payload to scope retrieval to that document.

---

## 🔑 Environment Variables

Create a `.env` file in the root directory:

```env
# LLM Providers
GROQ_API_KEY=gsk_your_groq_key_here
OPENAI_API_KEY=sk-your_openai_key          # Optional
OPENROUTER_API_KEY=sk-or-your_key           # Optional (for OpenRouter models)

# Vector Store
PINECONE_API_KEY=your_pinecone_key
PINECONE_INDEX_NAME=your-index-name

# Embeddings (local, no key needed for HuggingFace)
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Optional Ollama (if running locally)
OLLAMA_BASE_URL=http://localhost:11434
```

---

## 📂 Project Structure

```
rag/
├── main.py                        # FastAPI app entry point
├── requirements.txt               # All Python dependencies
├── .env                           # Your secrets (never commit this!)
├── memory.db                      # SQLite: LangGraph thread memory + user/thread data
├── okf_knowledge_graph.json       # Extracted entity-relationship triples (JSON)
│
├── okf_vault/                     # Markdown full-text files for BM25 corpus indexing
│   └── *.md
│
├── uploads/                       # Uploaded documents (served as static files)
│   └── *.pdf
│
└── app/
    ├── api/
    │   └── routes.py              # All FastAPI endpoints: /chat, /upload, /users, /threads
    │
    ├── models/
    │   └── schemas.py             # Pydantic models: ChatRequest, UserCreate, ThreadCreate
    │
    ├── graphs/                    # LangGraph pipelines (one file per version)
    │   ├── state.py               # Shared AgentState TypedDict
    │   ├── v0_chat.py             # Bare LLM chat
    │   ├── v1_rag.py              # Basic vector RAG
    │   ├── v2_advanced_rag.py     # Reranker RAG
    │   ├── v3_hybrid_rag.py       # Dense + BM25 + RRF RAG
    │   ├── v4_agentic_rag.py      # Multi-query agentic RAG
    │   ├── v5_self_correcting_rag.py  # Judge loop RAG
    │   ├── v6_okf_rag.py          # Knowledge Graph only
    │   ├── v7_master_rag.py       # Master orchestrator (sequential)
    │   └── v8_orchestrator.py     # ⭐ Parallel multi-agent orchestrator
    │
    └── services/
        ├── llm_factory.py         # get_llm(provider, model) factory
        ├── embed_factory.py       # Local embedding generation
        ├── vector_store.py        # Pinecone vector store wrapper
        ├── reranker.py            # Cross-Encoder reranker
        ├── fusion.py              # Reciprocal Rank Fusion (RRF)
        ├── sql_tool.py            # SQLite schema inspector + query executor
        ├── jev_engine.py          # System-1 JEV classification LLM
        ├── data_analyst.py        # Code-generating Data Analyst agent
        ├── python_sandbox.py      # Secure subprocess Python executor
        ├── okf_service.py         # OKF triple extraction + Markdown vault generator
        ├── document.py            # Universal document parser (PDF, images, etc.)
        └── vision_service.py      # Vision model for image understanding
```

---

## 🔧 Extending the System

### Add a New Specialist Agent to V8

1. **Create the agent function** in `v8_orchestrator.py`:
```python
def my_new_agent(state: AgentState):
    # Do your work...
    return {"context_blocks": ["--- MY AGENT RESULTS ---\n" + result]}
```

2. **Register the node:**
```python
v8_workflow.add_node("my_agent", my_new_agent)
```

3. **Add it to the router:**
```python
def route_agents(state: AgentState):
    ...
    if state.get("needs_my_thing"):
        active_agents.append("my_agent")
    ...
```

4. **Wire its output to the synthesizer:**
```python
v8_workflow.add_edge("my_agent", "synthesizer")
```

5. **Update the JEV prompt** in `jev_engine.py` so the System-1 LLM knows when to set `needs_my_thing = True`.

### Swap the Vector Store

Replace `app/services/vector_store.py` with a FAISS, Chroma, or Weaviate implementation. The LangChain interface is the same — the rest of the graph needs no changes.

### Swap the Embedding Model

Edit `EMBEDDING_MODEL` in `.env`. If using a local model, ensure it's available in `embed_factory.py`.

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| **API Framework** | FastAPI + Uvicorn |
| **Agent Orchestration** | LangGraph (StateGraph) |
| **LLM Providers** | Groq (cloud, free tier), Ollama (local), OpenRouter |
| **Vector Store** | Pinecone |
| **Embeddings** | Sentence-Transformers (local, free) |
| **Sparse Retrieval** | BM25 (rank-bm25) |
| **Reranker** | Cross-Encoder (sentence-transformers) |
| **Fusion** | Reciprocal Rank Fusion (custom) |
| **Knowledge Graph** | JSON triples (custom OKF format) |
| **Data Analyst** | Pandas + SQLite in secure subprocess sandbox |
| **Memory** | SQLite (LangGraph checkpointer + user/thread store) |
| **Document Parsing** | PyMuPDF + pytesseract (OCR) |
| **Data Validation** | Pydantic v2 |

---

## ⚖️ Copyright

**© All Rights Reserved.**

This project — including all source code, architecture, agent designs, prompt engineering, and documentation — is the exclusive intellectual property of the author. No part of this repository may be copied, modified, merged, published, distributed, sublicensed, or used in any commercial or non-commercial product without explicit written permission from the author.

---

*Built with ❤️ iteratively — from a 21-line chat bot to a parallel multi-agent AI system.*
