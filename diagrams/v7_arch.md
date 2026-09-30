```mermaid
flowchart TD
    subgraph InitStage ["1. Initialization & Context Injection"]
        UserQuery["User Input Query + Thread ID"]
        Checkpointer["SqliteSaver (memory.db)"]
        UserDB[("users Table")]

        UserDB -->|Pull long_term_context| InjectProfile["Inject [USER PROFILE FACTS] into System Prompt"]
        Checkpointer -->|Load Past Messages| MessageHistory["Load Conversation Turns into State['messages']"]
        
        UserQuery --> StatePrep["Initialize AgentState"]
        InjectProfile --> StatePrep
        MessageHistory --> StatePrep
    end

    subgraph Node1 ["2. Node: Unified Query Analyzer (Groq Llama-3.1)"]
        StatePrep --> AnalyzerCall["Invoke with_structured_output(QueryAnalysis)"]
        AnalyzerCall --> AnalysisOutput{"Generate Dual Plan"}
        AnalysisOutput --> GenQueries["Generate 3 Search Queries:<br/>• Keyword Query<br/>• Semantic Query<br/>• Broad Query"]
        AnalysisOutput --> GenEntities["Extract 1-2 Core Entities:<br/>• Names / Nouns / Places"]
        
        GenQueries --> PackState["Pack into State['search_queries']"]
        GenEntities --> PackState
    end

    subgraph Node2 ["3. Node: Master Hybrid Retriever"]
        PackState --> BranchCheck{"Check Active Toggles"}
        
        %% Branch A: OKF Graph
        subgraph OKFBranch ["Branch A: OKF Knowledge Graph (if use_okf == True)"]
            BranchCheck -->|use_okf == True| ReadGraph["Read okf_knowledge_graph.json"]
            ReadGraph --> MatchTriples["Match Extracted Entities against Subject & Object"]
            MatchTriples --> FormatTriples["Format: [doc] Subject | Predicate | Object"]
        end
        
        %% Branch B: Hybrid RAG
        subgraph RAGBranch ["Branch B: Multi-Query Hybrid RAG (if use_rag == True)"]
            BranchCheck -->|use_rag == True| QueryLoop["For each query in 3 Search Queries"]
            
            QueryLoop --> LaneA["Lane A: Pinecone Dense (k=10)<br/>Embed via BAAI/bge-m3"]
            QueryLoop --> LaneB["Lane B: Local BM25 Sparse (k=10)<br/>Keyword Term Frequency"]
            
            LaneA --> PoolResults["Pool All Dense & Sparse Results"]
            LaneB --> PoolResults
            
            PoolResults --> RRF["Reciprocal Rank Fusion (RRF)<br/>Score = Σ (1 / (Rank + 60))"]
            RRF --> RRFDedup["Text-Key Deduplication<br/>(Drop duplicate chunks from multi-uploads)"]
            
            RRFDedup --> Reranker["Cross-Encoder Deep Reranker<br/>(ms-marco-MiniLM-L-6-v2)"]
            Reranker --> ScorePairs["Predict Query-Chunk Relevance Logits"]
            ScorePairs --> Top3["Slice Top-3 Elite Chunks"]
        end
        
        FormatTriples --> SynthContext["Master Context Synthesis"]
        Top3 --> SynthContext
        
        SynthContext --> FinalContextBlock["Build Final Context Block:<br/>1. --- VERIFIED KNOWLEDGE GRAPH FACTS ---<br/>2. --- RETRIEVED DOCUMENT TEXT ---"]
    end

    subgraph Node3 ["4. Node: Generator Agent & Checkpointing"]
        FinalContextBlock --> Generator["Invoke Groq Llama-3.1 Generator"]
        Generator --> ApplyRules["Apply Enterprise Guardrails:<br/>• Zero Hallucination (Strict Grounding)<br/>• Mandatory Citations: (Source: doc, Page X)"]
        ApplyRules --> GenReply["Generate Final Cited Answer"]
        
        GenReply --> CommitMemory["SqliteSaver: Commit Turn to memory.db"]
        CommitMemory --> APIResponse["Return JSON Response: { 'reply': ai_message }"]
    end```