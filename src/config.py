"""
DocuMind AI: Configuration Module
Handles environment variables, default hyperparameters, and directory paths.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_PERSIST_DIR = DATA_DIR / "chroma_db"
SAMPLE_DOCS_DIR = PROJECT_ROOT / "sample_docs"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)

# Load .env from project root if present
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

# Document Chunking Hyperparameters
# Why 1000 / 200?
# - 1000 characters (~200-250 tokens) captures a complete paragraph or conceptual thought.
# - 200 characters overlap ensures sentences split at chunk boundaries retain semantic context.
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

# Retrieval & Vector Search Settings
DEFAULT_COLLECTION_NAME = "documind_enterprise_docs"
DEFAULT_TOP_K = 4
DEFAULT_SCORE_THRESHOLD = 0.4  # Minimum cosine similarity to filter out irrelevant noise

# Model Configurations
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

DEFAULT_LLM_PROVIDER = os.getenv("DEFAULT_LLM_PROVIDER", "groq")  # 'groq' or 'gemini'
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
DEFAULT_GEMINI_MODEL = "gemini-1.5-flash"
DEFAULT_LLM_MODEL = DEFAULT_GROQ_MODEL if DEFAULT_LLM_PROVIDER == "groq" else DEFAULT_GEMINI_MODEL

DEFAULT_EMBEDDING_PROVIDER = "huggingface"  # Options: 'huggingface' (offline free) or 'gemini'
DEFAULT_HUGGINGFACE_EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEMINI_EMBEDDING = "models/text-embedding-004"
