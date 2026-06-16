import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env using absolute path and force override
load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)

# API Config
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "college_notes")

# Retrieval parameters
try:
    SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.70"))
except ValueError:
    SIMILARITY_THRESHOLD = 0.70

try:
    TOP_K = int(os.getenv("TOP_K", "5"))
except ValueError:
    TOP_K = 5

# Chunking parameters
try:
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
except ValueError:
    CHUNK_SIZE = 500

try:
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
except ValueError:
    CHUNK_OVERLAP = 50

# Data paths
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Ensure directories exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
