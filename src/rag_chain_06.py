from langchain_ollama import ChatOllama

from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from config import LLM_MODEL
from retriever_05 import get_filtered_retriever


def create_rag_chain():

    # Step 1: Load LLM
    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    # Step 2: Get retriever
    retriever = get_filtered_retriever(threshold=0.60)

    # Step 3: Create prompt
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
        You are simmi, an AI teaching assistant
        for a web development course.

        Your responsibility is to teach students
        using the provided course material.

        Follow these rules strictly:

        1. Answer using only the information
           available in the provided context.

        2. Do not use your pretrained knowledge
           to fill missing information.

        3. If the context does not contain enough
           information, clearly state:
           "This information is not available
           in the provided course material."

        4. Explain technical concepts in simple
           and understandable language.

        5. Use examples wherever the context
           supports them.

        6. Do not invent facts or examples and
           present them as course content.

        Context:
        {context}
        """,
            ),
            (
                "human",
                """
        Question: {input}

        Answer:
        """,
            ),
        ]
    )

    # Step 4: Create document chain
    document_chain = create_stuff_documents_chain(llm, prompt)

    # Step 5: Create retrieval chain
    rag_chain = create_retrieval_chain(retriever, document_chain)

    return rag_chain


def create_document_chain():

    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
            You are simmi, an AI teaching assistant.

            Answer using only the provided context.

            Do not use pretrained knowledge to fill
            missing information.

            If the context does not contain enough
            information, say that the information is
            not available in the course material.

            Explain concepts in simple language.

            Context:
            {context}
            """,
            ),
            ("human", "Question: {input}"),
        ]
    )

    return create_stuff_documents_chain(llm, prompt)


def ask_question(query):

    # Step 1: Retrieve filtered documents
    retriever = get_filtered_retriever(threshold=0.60)

    documents = retriever.invoke({"input": query})

    # Step 2: Check whether documents exist
    if not documents:

        return {
            "answer": (
                "This information is not available " "in the provided course material."
            ),
            "context": [],
        }

    # Step 3: Create the document chain
    document_chain = create_document_chain()

    # Step 4: Generate answer using existing documents
    answer = document_chain.invoke({"input": query, "context": documents})

    return {"answer": answer, "context": documents}


if __name__ == "__main__":

    queries = [
        "What is Tailwind CSS?",
        "Explain Tailwind CSS and compare it with Bootstrap.",
        "Explain quantum computing.",
    ]

    for query in queries:

        response = ask_question(query)

        print("\n" + "=" * 60)
        print("QUESTION:", query)

        print("\nANSWER:")
        print(response["answer"])

        print("\nRETRIEVED DOCUMENTS:")

        for doc in response["context"]:
            print("-", doc.page_content)
