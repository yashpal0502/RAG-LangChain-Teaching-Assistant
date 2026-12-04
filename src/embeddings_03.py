from langchain_ollama import OllamaEmbeddings

from src.config import EMBEDDING_MODEL


def get_embedding_model():
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return embeddings


def generate_document_embeddings(documents):

    embeddings = get_embedding_model()

    texts = [document.page_content for document in documents]

    vectors = embeddings.embed_documents(texts)

    return vectors


def generate_query_embedding(query):
    embeddings = get_embedding_model()
    vector = embeddings.embed_query(query)

    return vector
