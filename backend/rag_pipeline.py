from __future__ import annotations
from typing import List, Dict, Any
from .vectordb import FaissStore
from .settings import settings

# Optional reranker
try:
    from sentence_transformers import CrossEncoder
    CE = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2") if settings.RERANK else None
except Exception:
    CE = None

def rerank(query: str, hits: List[Dict[str, Any]]):
    if not CE or not hits:
        return hits
    pairs = [(query, h["text"]) for h in hits]
    scores = CE.predict(pairs)
    ranked = sorted(zip(hits, scores), key=lambda x: x[1], reverse=True)
    return [dict(h, rerank=float(s)) for h, s in ranked]

SYSTEM_PROMPT = """You are a helpful assistant that answers using only the provided context.
- Be concise (4-8 sentences).
- Include numeric citations like [1], [2] that map to the sources.
- If the answer is not in the context, say you don't know from the docs.
"""

def _default_llm(prompt: str) -> str:
    # Fallback mock for offline testing
    return "[MOCK ANSWER] This is a placeholder synthesis based on the provided context.\n\n" + prompt[:400]

def synthesize(llm_client, query: str, hits: List[Dict[str, Any]]):
    context_blocks, bib = [], []
    for i, h in enumerate(hits, 1):
        context_blocks.append(f"[{i}] {h['text']}")
        bib.append(f"[{i}] {h['source']}#chunk-{h['chunk_id']}")
    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"User question: {query}\n\n"
        f"Context:\n" + "\n\n".join(context_blocks) + "\n\n"
        f"Produce answer + citations."
    )
    answer = (llm_client or _default_llm)(prompt)
    return {"answer": answer, "citations": bib, "contexts": hits}

def query_rag(llm_client, query: str, k: int | None = None):
    store = FaissStore(settings.VECTOR_DB_DIR, settings.MODEL_EMBED)
    hits = store.search(query, k or settings.TOP_K)
    hits = rerank(query, hits)
    return synthesize(llm_client, query, hits[: (k or settings.TOP_K)])
