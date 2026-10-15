from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

print("Loading Cross-Encoder model... (This will take a few seconds on first boot)")
# We use a very small, ultra-fast model perfect for CPU inference
reranker_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)

def rerank_documents(query: str, documents: list[Document], top_n: int = 5) -> list[Document]:
    best_docs, _ = rerank_documents_with_scores(query, documents, top_n=top_n)
    return best_docs

def rerank_documents_with_scores(query: str, documents: list[Document], top_n: int = 5) -> tuple[list[Document], list[float]]:
    if not documents:
        return [], []

    # Prepare pairs: [(query, chunk1), (query, chunk2), ...]
    pairs = [[query, doc.page_content] for doc in documents]
    
    # Predict scores (logits)
    scores = reranker_model.predict(pairs)
    
    scored_docs = list(zip(documents, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    
    # ⚡ THIS IS WHERE THE LOGS ARE PRINTED IN YOUR TERMINAL ⚡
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