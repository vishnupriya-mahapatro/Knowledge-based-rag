from __future__ import annotations
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from .ingest import ingest_all
from .rag_pipeline import query_rag
from .settings import settings
import shutil, os

app = FastAPI(title="KB RAG API", version="0.1.0")

class QueryReq(BaseModel):
    query: str
    k: int | None = None

def llm_call(prompt: str) -> str:
    # Switchable LLM: by default we return a mock for offline use.
    if settings.LLM == "mock" or not settings.OPENAI_API_KEY:
        # You can plug real LLMs later by setting env vars and adding a provider.
        return "[MOCK LLM OUTPUT]\n" + prompt[:600]
    # Example (commented to avoid mandatory dependency):
    # from openai import OpenAI
    # client = OpenAI(api_key=settings.OPENAI_API_KEY)
    # resp = client.chat.completions.create(model=settings.LLM, messages=[{"role":"user","content":prompt}])
    # return resp.choices[0].message.content
    return "[LLM NOT CONFIGURED] Set OPENAI_API_KEY and LLM_MODEL env vars."

@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    os.makedirs(settings.RAW_DIR, exist_ok=True)
    uploaded = []
    for f in files:
        dst = os.path.join(settings.RAW_DIR, f.filename)
        with open(dst, "wb") as out:
            shutil.copyfileobj(f.file, out)
        uploaded.append(f.filename)
    return {"uploaded": uploaded, "raw_dir": settings.RAW_DIR}

@app.post("/ingest")
def ingest_endpoint():
    stats = ingest_all()
    return {"status": "ok", **stats}

@app.post("/query")
def query_endpoint(req: QueryReq):
    res = query_rag(llm_call, req.query, req.k)
    return res
