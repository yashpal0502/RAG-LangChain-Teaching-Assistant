from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"

VIDEO_DIR = DATA_DIR / "videos"

AUDIO_DIR = DATA_DIR / "audios"

JSON_DIR = DATA_DIR / "jsons"

EMBEDDINGS_DIR = DATA_DIR / "embeddings"

VECTORSTORE_DIR = DATA_DIR / "vectorstore"


# Model configurations
EMBEDDING_MODEL = "bge-m3"

LLM_MODEL = "llama3.2"
