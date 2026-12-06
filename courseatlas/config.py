import os
from pathlib import Path

from courseatlas import db


def get_chroma_dir() -> Path:
    """Return the persistent ChromaDB directory, respecting env overrides."""
    override = os.environ.get("COURSEATLAS_CHROMA_DIR")
    if override:
        return Path(override)
    return db.DB_PATH.parent / "chroma"


CHROMA_COLLECTION = os.environ.get("COURSEATLAS_CHROMA_COLLECTION", "courseatlas_chunks")

# Embeddings & optional reranker
EMBEDDING_MODEL = os.environ.get("COURSEATLAS_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.environ.get("COURSEATLAS_RERANKER_MODEL", "BAAI/bge-reranker-base")
USE_RERANKER = os.environ.get("COURSEATLAS_USE_RERANKER", "0").lower() in {"1", "true", "yes"}

# Chunking (tuned so a normal slide/page stays a single chunk; long pages split cleanly)
CHUNK_SIZE = int(os.environ.get("COURSEATLAS_CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.environ.get("COURSEATLAS_CHUNK_OVERLAP", "150"))

# Retrieval
DEFAULT_TOP_K = int(os.environ.get("COURSEATLAS_TOP_K", "5"))
RERANK_CANDIDATES = int(os.environ.get("COURSEATLAS_RERANK_CANDIDATES", "20"))

# Local LLM via Ollama
OLLAMA_MODEL = os.environ.get("COURSEATLAS_LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_TEMPERATURE = float(os.environ.get("COURSEATLAS_LLM_TEMPERATURE", "0.2"))
MAX_HISTORY_TURNS = int(os.environ.get("COURSEATLAS_MAX_HISTORY_TURNS", "6"))
# qwen3's thinking mode writes hidden reasoning before every answer, which makes answers several
# times slower. Answers are grounded in retrieved slides, so it's off unless explicitly enabled.
LLM_THINKING = os.environ.get("COURSEATLAS_LLM_THINKING", "0").lower() in {"1", "true", "yes"}
# How long Ollama keeps the model in memory after a request, so it isn't reloaded between questions.
LLM_KEEP_ALIVE = os.environ.get("COURSEATLAS_LLM_KEEP_ALIVE", "30m")
# Upper bound on answer length in tokens, so one rambling answer can't take minutes.
LLM_MAX_ANSWER_TOKENS = int(os.environ.get("COURSEATLAS_LLM_MAX_ANSWER_TOKENS", "512"))


def ollama_kwargs(thinking: bool = False) -> dict:
    """Shared ChatOllama settings: keep the model loaded, and set qwen3's thinking mode explicitly."""
    kwargs = {"keep_alive": LLM_KEEP_ALIVE}
    if OLLAMA_MODEL.startswith("qwen3"):
        kwargs["reasoning"] = thinking
    return kwargs
