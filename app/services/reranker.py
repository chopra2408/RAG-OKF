from typing import Optional, List, Tuple
from langchain_core.documents import Document

_reranker_model = None

def get_reranker_model():
    """Lazy loader for CrossEncoder model to eliminate 25s startup penalty on boot and tests."""
    global _reranker_model
    if _reranker_model is None:
        print("[RERANKER] Loading Cross-Encoder model (ms-marco-MiniLM-L-6-v2)...")
        from sentence_transformers import CrossEncoder
        _reranker_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)
    return _reranker_model

def rerank_documents(query: str, documents: list[Document], top_n: int = 5) -> list[Document]:
    best_docs, _ = rerank_documents_with_scores(query, documents, top_n=top_n)
    return best_docs

def rerank_documents_with_scores(query: str, documents: list[Document], top_n: int = 5) -> tuple[list[Document], list[float]]:
    if not documents:
        return [], []

    model = get_reranker_model()

    # Prepare pairs: [(query, chunk1), (query, chunk2), ...]
    pairs = [[query, doc.page_content] for doc in documents]
    
    # Predict scores (logits)
    scores = model.predict(pairs)
    
    scored_docs = list(zip(documents, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    
    print("\n--- RERANKER SCORES ---")
    best_docs = []
    top_scores = []
    for i, (doc, score) in enumerate(scored_docs[:top_n]):
        page = doc.metadata.get('page', 'N/A')
        print(f"Rank {i+1} | Score: {score:.4f} | Page: {page}")
        doc.metadata["reranker_score"] = float(score)
        best_docs.append(doc)
        top_scores.append(float(score))
    print("-----------------------\n")
    
    return best_docs, top_scores
