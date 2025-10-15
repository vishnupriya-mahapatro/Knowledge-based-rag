import os
from pydantic import BaseSettings

class Settings(BaseSettings):
    VECTOR_DB_DIR: str = os.getenv("VECTOR_DB_DIR", "./data/store")
    RAW_DIR: str = os.getenv("RAW_DIR", "./data/raw")
    MODEL_EMBED: str = os.getenv("MODEL_EMBED", "sentence-transformers/all-MiniLM-L6-v2")
    LLM: str = os.getenv("LLM_MODEL", "mock")  # set to 'mock' by default
    TOP_K: int = int(os.getenv("TOP_K", "6"))
    RERANK: bool = os.getenv("RERANK", "true").lower() == "true"
    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")

settings = Settings()
