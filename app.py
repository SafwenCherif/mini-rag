"""Streamlit UI: question -> answer + sources, diagnostic mode, session history."""
import streamlit as st

from rag import config
from rag.generation import answer, llm_name
from rag.vectorstore import get_collection

st.set_page_config(page_title="Mini RAG – Dense Retrieval", page_icon="📚", layout="wide")
st.title("📚 Assistant documentaire RAG")
st.caption("Corpus : SBERT, DPR, HyDE (articles arXiv) · Embeddings : nomic-embed-text · "
           f"Vector store : Chroma · LLM : {llm_name()}")

with st.sidebar:
    st.header("Paramètres")
    k = st.slider("Top-k", 1, 8, config.TOP_K)
    diagnostic = st.checkbox("Mode diagnostic (afficher les chunks récupérés)", value=False)
    try:
        st.success(f"Index prêt : {get_collection().count()} vecteurs")
    except Exception:
        st.error("Index introuvable : lancez `python scripts/build_index.py`")
    if st.button("Effacer l'historique"):
        st.session_state.history = []

if "history" not in st.session_state:
    st.session_state.history = []


def render(entry: dict, show_chunks: bool):
    with st.chat_message("user"):
        st.write(entry["question"])
    with st.chat_message("assistant"):
        st.write(entry["answer"])
        if entry["sources"]:
            st.markdown("**Sources :** " + " · ".join(f"`{s}` p.{p}" for s, p in entry["sources"]))
        if show_chunks:
            with st.expander("Chunks récupérés (diagnostic)", expanded=True):
                for i, c in enumerate(entry["chunks"], 1):
                    st.markdown(f"**[{i}]** `{c['source']}` p.{c['page']} · chunk {c['chunk_index']} · "
                                f"distance cosinus = {c['distance']:.3f}")
                    st.text(c["text"])


for e in st.session_state.history:
    render(e, diagnostic)

question = st.chat_input("Posez votre question sur le corpus…")
if question:
    with st.spinner("Recherche et génération…"):
        res = answer(question, k)
    entry = {"question": question, **res}
    st.session_state.history.append(entry)
    render(entry, diagnostic)
