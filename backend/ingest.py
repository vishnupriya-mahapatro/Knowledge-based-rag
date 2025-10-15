from __future__ import annotations
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from .vectordb import FaissStore
from .settings import settings

def load_texts(raw_dir: str):
    for p in Path(raw_dir).glob("**/*"):
        if p.is_dir():
            continue
        suffix = p.suffix.lower()
        try:
            if suffix in [".txt", ".md"]:
                yield p, p.read_text(encoding="utf-8", errors="ignore")
            elif suffix == ".pdf":
                text_parts = []
                reader = PdfReader(str(p))
                for page in reader.pages:
                    text_parts.append(page.extract_text() or "")
                yield p, "\n".join(text_parts)
        except Exception:
            # Skip unreadable files silently for robustness
            continue

def chunk_text(text: str, source: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", ". ", " "]
    )
    for i, ch in enumerate(splitter.split_text(text)):
        yield {"text": ch, "source": str(source), "chunk_id": i}

def ingest_all():
    store = FaissStore(settings.VECTOR_DB_DIR, settings.MODEL_EMBED)
    count_docs, count_chunks = 0, 0
    for path, text in load_texts(settings.RAW_DIR):
        chunks = list(chunk_text(text, str(path)))
        if chunks:
            store.add(chunks)
            count_docs += 1
            count_chunks += len(chunks)
    return {"docs": count_docs, "chunks": count_chunks}

if __name__ == "__main__":
    stats = ingest_all()
    print({"ingested_docs": stats["docs"], "chunks": stats["chunks"]})
