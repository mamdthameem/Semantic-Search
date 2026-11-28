# Single file containg all the env variables

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root (one folder above src/)
_env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_env_path)

# --- MinIO (PDF storage) ---
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
MINIO_BUCKET_NAME = os.getenv("MINIO_BUCKET_NAME")

# --- Cloudflare Vectorize ---
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")
VECTORIZE_INDEX_NAME = os.getenv("VECTORIZE_INDEX_NAME")

# --- Ollama (local LLM, last resort in the RAG fallback chain) ---
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Skips straight to Ollama, bypassing Gemini/Cloudflare entirely — a dev-time
# toggle for when the other two are known to be down (e.g. Cloudflare's token
# still lacks Workers AI permission) and waiting through their guaranteed
# failures every question gets old. Set OLLAMA_ONLY=true in .env to enable;
# unset/false restores the normal Gemini -> Cloudflare -> Ollama order.
OLLAMA_ONLY = os.getenv("OLLAMA_ONLY", "false").lower() == "true"

# --- Gemini (primary LLM in the RAG fallback chain) ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.7-flash")

# --- Cloudflare Workers AI (middle fallback; reuses the Vectorize account/token above) ---
CLOUDFLARE_WORKERS_AI_MODEL = os.getenv("CLOUDFLARE_WORKERS_AI_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")
