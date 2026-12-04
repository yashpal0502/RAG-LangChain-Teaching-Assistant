from langchain_ollama import ChatOllama

from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from config import LLM_MODEL
from retriever_05 import get_retriever


def create_rag_chain():

    # Step 1: Load LLM
    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    # Step 2: Get retriever
    retriever = get_retriever()

    # Step 3: Create prompt
    prompt = ChatPromptTemplate.from_template("""
    You are an AI teaching assistant.

    Answer the student's question using the
    following retrieved context.

    If the answer is not available in the context,
    clearly say that the information is not available
    in the course material.

    Explain concepts in simple language.

    Context:
    {context}

    Question:
    {input}

    Answer:
    """)

    # Step 4: Create document chain
    document_chain = create_stuff_documents_chain(llm, prompt)

    # Step 5: Create retrieval chain
    rag_chain = create_retrieval_chain(retriever, document_chain)

    return rag_chain


if __name__ == "__main__":

    rag_chain = create_rag_chain()

    query = "What is Tailwind CSS?"

    response = rag_chain.invoke({"input": query})

    print("\nQuestion:", query)

    print("\nAnswer:")
    print(response["answer"])

    print("\nRetrieved Documents:")

    for doc in response["context"]:
        print("\n", doc.page_content)
        print("Video:", doc.metadata.get("title"))
