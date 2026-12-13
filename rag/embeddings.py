"""Step 4: Embeddings (Ollama, nomic-embed-text)."""
import ollama

from .config import EMBED_MODEL, OLLAMA_HOST

_client = ollama.Client(host=OLLAMA_HOST)


def embed_texts(texts: list[str], prefix: str = "search_document: ", batch: int = 32) -> list[list[float]]:
    """Embed a list of texts. nomic-embed-text expects a task prefix."""
    out = []
    for i in range(0, len(texts), batch):
        resp = _client.embed(model=EMBED_MODEL, input=[prefix + t for t in texts[i:i + batch]])
        out.extend(resp["embeddings"])
    return out


def embed_query(question: str) -> list[float]:
    return embed_texts([question], prefix="search_query: ")[0]
