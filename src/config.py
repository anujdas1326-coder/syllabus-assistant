"""All settings in one place."""
import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Paths
DATA_DIR = "data"
VECTORSTORE_DIR = "vectorstore"

# Chunking
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Retrieval
TOP_K = 4

# Models (Google sometimes renames them; override via .env if needed)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

# Shown when the answer is not in the documents
NOT_FOUND_MSG = "I don't know. This was not found in the documents."
