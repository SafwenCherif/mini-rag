# Mini-RAG : assistant documentaire sur la recherche dense (SBERT, DPR, HyDE)

Application de question-réponse fondée sur le **Retrieval-Augmented Generation** (module *Prompt Engineering & Agentic IA*, 5ème année GI DS).
Le pipeline complet est implémenté : Loading → Parsing/Preprocessing → Chunking & Metadata → Embeddings → Indexing (vector store) → Retrieval Top-k → Context Augmentation → Answer Generation avec sources.

## Corpus (`corpus/`)
3 articles arXiv publics (PDF à texte extractible, 35 pages au total) : Sentence-BERT, Dense Passage Retrieval, HyDE. URLs dans [`corpus/SOURCES.md`](corpus/SOURCES.md).

## Choix techniques
| Étape | Outil | Justification |
|---|---|---|
| Parsing | PyMuPDF | rapide, texte propre, numéro de page ; bibliographie exclue |
| Chunking | LangChain `RecursiveCharacterTextSplitter` (800 car., overlap 120) | coupe sur paragraphes/phrases |
| Embeddings | Ollama `nomic-embed-text` (768 dim.) | local, gratuit, sans clé API |
| Vector store | ChromaDB persistant (HNSW, cosinus) | simple, métadonnées natives |
| LLM | **Groq API** `openai/gpt-oss-20b` si `GROQ_API_KEY` est défini, sinon Ollama `llama3.1:8b` (temperature 0) | Groq : rapide ; Ollama : repli local sans clé |
| Interface | Streamlit | chat, mode diagnostic, historique |

## Structure
```
app.py                 interface Streamlit
rag/loader.py          étapes 1-2  : chargement, parsing, nettoyage
rag/chunking.py        étape 3     : chunking + métadonnées
rag/embeddings.py      étape 4     : embeddings
rag/vectorstore.py     étape 5     : indexation / stockage Chroma
rag/retrieval.py       étape 6     : retrieval Top-k
rag/generation.py      étapes 7-8  : prompt (augmentation) + génération + sources
scripts/build_index.py construit l'index (étapes 1-5)
scripts/inspect_pipeline.py affiche les résultats intermédiaires```

## Installation et lancement
Prérequis : Python 3.10+, [Ollama](https://ollama.com) lancé.
```bash
ollama pull nomic-embed-text && ollama pull llama3.1:8b
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/build_index.py     # indexation (165 chunks / vecteurs)
streamlit run app.py              # interface sur http://localhost:8501
```
**Utiliser Groq** (optionnel) : créer une clé sur console.groq.com, puis `cp .env.example .env` et renseigner `GROQ_API_KEY=...` (`.env` est ignoré par git ; aucune clé n'est dans le dépôt). Sans clé, l'application utilise Ollama automatiquement ; `LLM_PROVIDER=ollama|groq` force le choix.

## Fonctionnalités
- Question → réponse + sources (document, page).
- **Mode diagnostic** (barre latérale) : chunks Top-k, source, page, distance cosinus.
- Refus explicite si l'information est absente (seuil de distance + consigne du prompt).
- Historique conservé pendant la session.
