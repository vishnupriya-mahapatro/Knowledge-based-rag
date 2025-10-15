# Knowledge-base Search Engine (RAG)

A minimal, local-first **Retrieval-Augmented Generation (RAG)** system that ingests your PDFs/TXT and answers questions with citations.

## Features
- PDF/TXT ingestion → smart chunking → embeddings → FAISS vector index
- Top-k semantic retrieval (+ optional cross-encoder rerank)
- LLM synthesis (mock by default; easily switch to real LLM)
- FastAPI backend (`/upload`, `/ingest`, `/query`)
- Optional Streamlit UI

## Quickstart

### 1) Setup
```bash
cd backend
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Put documents
Place PDFs/TXT into `../data/raw/` or upload via UI later.

### 3) Run API
```bash
uvicorn app:app --reload
```

### 4) (Optional) Run UI
In another terminal:
```bash
cd ../ui
streamlit run app.py
```
UI expects API at `http://localhost:8000` (change via `st.secrets` if needed).

## Switching to a real LLM
Set environment variables before starting the API:
```bash
export OPENAI_API_KEY=sk-...         # your key
export LLM_MODEL=gpt-4o-mini         # any chat model you have access to
```
Then replace the `llm_call` function in `backend/app.py` with your provider call.

## Project structure
```
backend/            # API + RAG pipeline
ui/                 # Streamlit app (optional)
data/raw/           # your source documents (input)
data/store/         # FAISS index + metadata (auto-created)
eval/               # (placeholder) metrics scripts
```

## API
- `POST /upload`  → multipart files → `{uploaded}`
- `POST /ingest`  → builds/updates FAISS index → `{docs, chunks}`
- `POST /query`   → `{"query":"...", "k":6}` → `{answer, citations, contexts}`

## Notes
- Defaults to **mock LLM** so you can test fully offline.
- Embeddings use `sentence-transformers/all-MiniLM-L6-v2` (lightweight).
- Reranker auto-disables if not installed correctly; it's optional.
