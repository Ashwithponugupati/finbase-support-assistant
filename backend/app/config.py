"""All settings, read from environment variables (or backend/.env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND / ".env")

DATA_DIR = BACKEND / "data"
INDEX_DIR = Path(os.getenv("INDEX_DIR", BACKEND / "vector_store"))
FRONTEND_DIST = BACKEND.parent / "frontend" / "dist"

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_CACHE = os.getenv("EMBED_CACHE") or None
EMBED_THREADS = int(os.getenv("EMBED_THREADS", "0")) or None   # None: one per core

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))     # characters; keeps the policy tables whole
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
PIECE_SIZE = int(os.getenv("PIECE_SIZE", "350"))        # searched pieces inside each chunk
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.55"))  # tuned in evaluation/

# Any OpenAI-compatible server: Ollama (default), Groq, Gemini, OpenAI ...
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "300"))
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "")   # e.g. "low" for openai/gpt-oss-120b
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))

CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
