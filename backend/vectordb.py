from __future__ import annotations
import os, json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class FaissStore:
    def __init__(self, path: str, model_name: str):
        self.path = path
        os.makedirs(path, exist_ok=True)
        self.meta_path = os.path.join(path, "meta.jsonl")
        self.index_path = os.path.join(path, "index.faiss")
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.metadata = []

    def _load(self):
        # Load or init index and metadata
        dim = self.model.get_sentence_embedding_dimension()
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
        else:
            self.index = faiss.IndexFlatIP(dim)
        # Load metadata lazily
        self.metadata = []
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.metadata.append(json.loads(line))

    def add(self, chunks: list[dict]):
        self._load()
        texts = [c["text"] for c in chunks]
        embs = self.model.encode(texts, normalize_embeddings=True)
        self.index.add(np.array(embs, dtype="float32"))
        with open(self.meta_path, "a", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        faiss.write_index(self.index, self.index_path)

    def search(self, query: str, k: int = 6) -> list[dict]:
        self._load()
        if self.index.ntotal == 0:
            return []
        q = self.model.encode([query], normalize_embeddings=True)
        scores, idxs = self.index.search(np.array(q, dtype="float32"), k)
        hits = []
        for s, i in zip(scores[0], idxs[0]):
            if i == -1: 
                continue
            meta = self.metadata[i]
            hits.append({"score": float(s), **meta})
        return hits
