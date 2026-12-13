"""Step 6: Retrieval (dense Top-k similarity search)."""
from .config import TOP_K
from .embeddings import embed_query
from .vectorstore import get_collection


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Vectorise the question and return the Top-k closest chunks (cosine distance)."""
    res = get_collection().query(query_embeddings=[embed_query(question)], n_results=k)
    return [
        {"text": d, "source": m["source"], "page": m["page"], "chunk_index": m["chunk_index"], "distance": dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]
