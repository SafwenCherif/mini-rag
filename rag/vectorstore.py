"""Step 5: Indexing & storage (ChromaDB, persistent, HNSW cosine)."""
import chromadb

from .config import CHROMA_DIR, COLLECTION
from .embeddings import embed_texts


def get_collection(reset: bool = False):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def index_chunks(chunks: list[dict]):
    """Embed all chunks and store them in Chroma. Returns the collection."""
    col = get_collection(reset=True)
    embeddings = embed_texts([c["text"] for c in chunks])
    col.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks], embeddings=embeddings)
    return col, len(embeddings[0])
