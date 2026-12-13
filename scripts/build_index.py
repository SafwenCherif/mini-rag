"""Run the indexing half of the pipeline (steps 1-5) and print intermediate results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import config
from rag.chunking import chunk_pages
from rag.loader import list_documents, load_corpus
from rag.vectorstore import index_chunks


def main():
    docs = list_documents()
    print(f"[1] Documents loaded: {len(docs)}")
    pages = load_corpus()
    print(f"[2] Pages with text: {len(pages)}")
    chunks = chunk_pages(pages)
    print(f"[3] Chunks: {len(chunks)} (chunk_size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")
    col, dim = index_chunks(chunks)
    print(f"[4-5] Embedding model={config.EMBED_MODEL}, dimension={dim}")
    print(f"[5] Chroma collection '{config.COLLECTION}': {col.count()} vectors indexed (HNSW, cosine)")


if __name__ == "__main__":
    main()
