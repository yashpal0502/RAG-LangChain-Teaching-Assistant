from langchain_chroma import Chroma

from .document_loader_02 import load_documents
from .embeddings_03 import get_embedding_model
from .config import vectorstore_dir, collection_name


def create_vectorstore():
    documents = load_documents()
    if not documents:
        raise ValueError("No documents found. Check your JSON directory.")

    embeddings = get_embedding_model()

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(vectorstore_dir),
    )

    ids = []

    for idx, document in enumerate(documents):

        chunk_id = str(idx)

        document.metadata["chunk_id"] = chunk_id

        ids.append(chunk_id)

    vectorstore.add_documents(documents=documents, ids=ids)

    print("ChromaDB vector store created successfully!")

    print("Total documents:", len(documents))

    return vectorstore


def load_vectorstore():

    embeddings = get_embedding_model()

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(vectorstore_dir),
    )

    return vectorstore


if __name__ == "__main__":

    create_vectorstore()
