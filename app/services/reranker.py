from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

print("Loading Cross-Encoder model... (This will take a few seconds on first boot)")
# We use a very small, ultra-fast model perfect for CPU inference
reranker_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)

def rerank_documents(query: str, documents: list[Document], top_n: int = 5) -> list[Document]:
    if not documents:
        return []

    # Prepare pairs: [(query, chunk1), (query, chunk2), ...]
    pairs = [[query, doc.page_content] for doc in documents]
    
    # Predict scores (0.0 to 1.0)
    scores = reranker_model.predict(pairs)
    
    scored_docs = list(zip(documents, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    
    # ⚡ THIS IS WHERE THE LOGS ARE PRINTED IN YOUR TERMINAL ⚡
    print("\n--- RERANKER SCORES ---")
    for i, (doc, score) in enumerate(scored_docs[:top_n]):
        page = doc.metadata.get('page', 'N/A')
        print(f"Rank {i+1} | Score: {score:.4f} | Page: {page}")
    print("-----------------------\n")
    
    best_docs = [doc for doc, score in scored_docs[:top_n]]
    return best_docs