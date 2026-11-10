from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
from app.core.config import settings
from app.services.embed_factory import get_embeddings


def _require_pinecone_credentials():
    if not settings.PINECONE_API_KEY:
        raise RuntimeError(
            "PINECONE_API_KEY is not configured. Add it to your environment before indexing documents."
        )


def get_vector_store(embed_provider: str = settings.DEFAULT_EMBED_PROVIDER):
    """Returns a connected Pinecone Vector Store instance."""
    _require_pinecone_credentials()

    embeddings = get_embeddings(provider=embed_provider)

    vector_store = PineconeVectorStore(
        index_name=settings.PINECONE_INDEX_NAME,
        embedding=embeddings,
        pinecone_api_key=settings.PINECONE_API_KEY,
    )

    return vector_store


def index_documents(chunks, user_id: str = None, embed_provider: str = settings.DEFAULT_EMBED_PROVIDER):
    """Embeds and pushes chunks to Pinecone with mandatory user_id ownership metadata."""
    if user_id:
        for chunk in chunks:
            if not hasattr(chunk, "metadata") or chunk.metadata is None:
                chunk.metadata = {}
            chunk.metadata["user_id"] = user_id

    vector_store = get_vector_store(embed_provider)
    vector_store.add_documents(chunks)
