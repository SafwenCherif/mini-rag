"""Steps 7-8: Context augmentation and answer generation."""
import re

import ollama

from .config import GROQ_MODEL, LLM_MODEL, LLM_PROVIDER, MAX_DISTANCE, OLLAMA_HOST, TOP_K
from .retrieval import retrieve

NO_ANSWER = "Information insuffisante : le corpus ne permet pas de répondre à cette question."

PROMPT_TEMPLATE = """You are a document assistant. Answer the QUESTION using ONLY the CONTEXT below.
Rules:
- Use no knowledge from outside the context.
- If the context does not contain the answer, reply exactly: "{no_answer}"
- Answer in the same language as the question (English question -> English answer, French question -> French answer), concisely, and cite the passages as [n].

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

_client = ollama.Client(host=OLLAMA_HOST)


def llm_name() -> str:
    return f"Groq · {GROQ_MODEL}" if LLM_PROVIDER == "groq" else f"Ollama · {LLM_MODEL}"


def generate(prompt: str) -> str:
    """Step 8 - call the LLM (Groq API or local Ollama), temperature 0."""
    if LLM_PROVIDER == "groq":
        from groq import Groq
        resp = Groq().chat.completions.create(
            model=GROQ_MODEL, temperature=0, messages=[{"role": "user", "content": prompt}])
        return resp.choices[0].message.content.strip()
    resp = _client.chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}],
                        options={"temperature": 0})
    return resp["message"]["content"].strip()


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Step 7 - Context augmentation: numbered chunks with their source/page + the question."""
    context = "\n\n".join(
        f"[{i}] (source: {c['source']}, page {c['page']})\n{c['text']}" for i, c in enumerate(chunks, 1)
    )
    return PROMPT_TEMPLATE.format(context=context, question=question, no_answer=NO_ANSWER)


def answer(question: str, k: int = TOP_K) -> dict:
    """Steps 6-8 end to end. Returns answer, retrieved chunks, used sources and the prompt."""
    chunks = retrieve(question, k)
    relevant = [c for c in chunks if c["distance"] <= MAX_DISTANCE]
    if not relevant:  # guard: nothing close enough in the corpus -> do not call the LLM
        return {"answer": NO_ANSWER, "chunks": chunks, "sources": [], "prompt": None}
    prompt = build_prompt(question, relevant)
    text = generate(prompt)
    if NO_ANSWER in text:
        sources = []
    else:  # keep the passages actually cited as [n]; fall back to all passages given to the LLM
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(relevant)}
        used = [relevant[i - 1] for i in sorted(cited)] or relevant
        sources = sorted({(c["source"], c["page"]) for c in used})
    return {"answer": text, "chunks": chunks, "sources": sources, "prompt": prompt}
