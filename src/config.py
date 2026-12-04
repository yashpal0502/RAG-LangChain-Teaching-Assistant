from pathlib import Path

# Project root directory
root_dir = Path(__file__).resolve().parent.parent

# Data directories
data_dir = root_dir / "data"

video_dir = data_dir / "videos"
audio_dir = data_dir / "audios"
json_dir = data_dir / "jsons"
embedding_dir = data_dir / "embeddings"
vectorstore_dir = data_dir / "vectorstore"

# ChromaDB configuration
collection_name = "sigma_web_development"

# Model configurations
EMBEDDING_MODEL = "bge-m3"
LLM_MODEL = "llama3.2"
