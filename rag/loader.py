"""Steps 1-2: Loading, parsing and preprocessing."""
import re
from pathlib import Path

import pymupdf

from .config import CORPUS_DIR


def list_documents(corpus_dir: Path = CORPUS_DIR) -> list[Path]:
    """Step 1 - Loading: list the PDF files of the corpus."""
    return sorted(corpus_dir.glob("*.pdf"))


def load_pdf_pages(path: Path) -> list[dict]:
    """Step 2 - Parsing: extract raw text page by page with PyMuPDF."""
    pages = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            pages.append({"source": path.name, "page": i, "text": page.get_text("text")})
    return pages


def build_vocab(pages: list[dict]) -> set[str]:
    """Words seen un-broken in the corpus, used to decide whether a line-end hyphen is a real hyphen."""
    return {w.lower() for p in pages for w in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", p["raw_text"].replace("-\n", "\0"))}


def cut_references(text: str, in_refs: bool) -> tuple[str, bool]:
    """Drop bibliography content: everything after a 'References' heading and following pages that
    are mostly citations (many 'Name ... 20xx.' entries)."""
    m = re.search(r"^\s*References\s*$", text, flags=re.M)
    if m:
        return text[:m.start()], True
    if in_refs and len(re.findall(r"\b(?:19|20)\d\d[a-z]?\.", text)) / max(len(text), 1) * 1000 > 1.5:
        return "", True
    return text, False


def clean_text(text: str, vocab: set[str] | None = None) -> str:
    """Step 2 - Preprocessing: fix extraction artefacts."""
    text = text.replace("­", "")                      # soft hyphens
    def _join(m):  # line-end hyphen: keep it for real compounds (cosine-similarity), drop it for split words
        a, b = m.group(1), m.group(2)
        if vocab and (a + "-" + b).lower() in vocab and (a + b).lower() not in vocab:
            return a + "-" + b
        return a + b
    text = re.sub(r"(\w+)-\n(\w+)", _join, text)
    for lig, rep in {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}.items():
        text = text.replace(lig, rep)                      # typographic ligatures
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)           # single newline -> space
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_corpus(corpus_dir: Path = CORPUS_DIR, drop_references: bool = True) -> list[dict]:
    """Load + clean every page of every document. Empty pages and bibliography content are dropped."""
    pages = []
    for path in list_documents(corpus_dir):
        pages.extend(load_pdf_pages(path))
    for p in pages:
        p["raw_text"] = p["text"]
    vocab = build_vocab(pages)
    out, in_refs, cur = [], False, None
    for p in pages:
        if p["source"] != cur:
            cur, in_refs = p["source"], False
        text = p["raw_text"]
        if drop_references:
            text, in_refs = cut_references(text, in_refs)
        p["text"] = clean_text(text, vocab)
        if p["text"]:
            out.append(p)
    return out
