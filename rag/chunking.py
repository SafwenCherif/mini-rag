"""Step 3: Chunking & metadata."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_pages(pages: list[dict]) -> list[dict]:
    """Split each page into chunks; keep source, page and chunk id as metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", ". ", " ", ""], keep_separator="end",
    )
    chunks = []
    for p in pages:
        for j, text in enumerate(splitter.split_text(p["text"])):
            chunks.append({
                "id": f"{p['source']}::p{p['page']}::c{j}",
                "text": text,
                "metadata": {"source": p["source"], "page": p["page"], "chunk_index": j},
            })
    return chunks
