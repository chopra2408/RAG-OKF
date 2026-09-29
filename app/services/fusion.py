from langchain_core.documents import Document

def reciprocal_rank_fusion(dense_docs: list[Document], sparse_docs: list[Document], k: int = 60) -> list[Document]:
    """
    Fuses two lists of retrieved documents using Reciprocal Rank Fusion (RRF).
    """
    fused_scores = {}
    doc_map = {}

    print("\n--- RRF FUSION STARTING ---")
    
    # 1. Process Dense (Pinecone) Results
    for rank, doc in enumerate(dense_docs):
        # We use the text content as a unique ID to deduplicate identical chunks!
        # (This solves your duplicate Chunk #6 problem from earlier!)
        doc_id = doc.page_content 
        
        if doc_id not in fused_scores:
            fused_scores[doc_id] = 0
            doc_map[doc_id] = doc
            
        fused_scores[doc_id] += 1 / (rank + k)

    # 2. Process Sparse (BM25) Results
    for rank, doc in enumerate(sparse_docs):
        doc_id = doc.page_content
        
        if doc_id not in fused_scores:
            fused_scores[doc_id] = 0
            doc_map[doc_id] = doc
            
        fused_scores[doc_id] += 1 / (rank + k)

    # 3. Sort by the new fused RRF score
    reranked_results = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    
    # 4. Extract the documents in their new order
    fused_docs = [doc_map[doc_id] for doc_id, _ in reranked_results]
    
    print(f"Fused {len(dense_docs)} Dense and {len(sparse_docs)} Sparse chunks into {len(fused_docs)} unique chunks.")
    print("---------------------------\n")
    
    return fused_docs