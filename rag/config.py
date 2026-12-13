"""Central configuration of the RAG pipeline."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "mini_rag"

EMBED_MODEL = "nomic-embed-text"      # Ollama, 768 dimensions
LLM_MODEL = "llama3.1:8b"             # Ollama, local
GROQ_MODEL = "openai/gpt-oss-20b"     # Groq API (cloud)


def _load_env(path=ROOT / ".env"):
    """Read KEY=VALUE lines from .env (not versioned) into os.environ."""
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


_load_env()

# Groq if a key is available (or LLM_PROVIDER=groq), otherwise local Ollama
LLM_PROVIDER = os.environ.get("LLM_PROVIDER") or ("groq" if os.environ.get("GROQ_API_KEY") else "ollama")
OLLAMA_HOST = "http://localhost:11434"

CHUNK_SIZE = 800        # characters
CHUNK_OVERLAP = 120     # characters
TOP_K = 4
# cosine distance above which a chunk is considered irrelevant (insufficient info guard)
MAX_DISTANCE = 0.55
