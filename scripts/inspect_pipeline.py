"""Print evidence of intermediate results (used for the Fiche screenshots)."""
import sys
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.chunking import chunk_pages
from rag.loader import build_vocab, clean_text, list_documents, load_corpus


def main():
    print("=== Loaded documents ===")
    print(f"{'file':<20}{'pages':>6}{'size (KB)':>11}")
    for p in list_documents():
        with pymupdf.open(p) as d:
            print(f"{p.name:<20}{len(d):>6}{p.stat().st_size // 1024:>11}")
    pages = load_corpus()
    print(f"\nPages kept for indexing (bibliography removed): {len(pages)} / 35")
    ex = next(p for p in pages if p["source"] == "1908.10084.pdf" and p["page"] == 2)
    print("\n=== RAW extraction (SBERT p.2, first 500 chars) ===")
    print(repr(ex["raw_text"][:500]))
    print("\n=== After clean_text (same page) ===")
    print(repr(clean_text(ex["raw_text"], build_vocab(pages))[:500]))
    chunks = chunk_pages(pages)
    print(f"\n=== Chunks: {len(chunks)} total; 2 examples ===")
    for c in (chunks[10], chunks[35]):
        print("\nid      :", c["id"])
        print("metadata:", c["metadata"])
        print("text    :", c["text"])


if __name__ == "__main__":
    main()
