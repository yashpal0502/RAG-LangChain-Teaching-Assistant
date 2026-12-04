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


# if __name__ == "__main__":

#     rag_chain = create_rag_chain()

#     queries = [
#         "What is Tailwind CSS?",
#         "Explain Tailwind CSS and compare it with Bootstrap.",
#         "Explain quantum computing.",
#     ]

#     for query in queries:

#         response = rag_chain.invoke({"input": query})

#         print("\n" + "=" * 60)
#         print("QUESTION:", query)

#         print("\nANSWER:")
#         print(response["answer"])

#         print("\nRETRIEVED DOCUMENTS:")

#         for doc in response["context"]:
#             print("-", doc.page_content)


# Inspect retrieval scores
from vectorstore_04 import load_vectorstore

vectorstore = load_vectorstore()

queries = [
    "What is Tailwind CSS?",
    "Compare Tailwind CSS with Bootstrap.",
    "Explain quantum computing.",
]

for query in queries:

    print("\nQUESTION:", query)

    results = vectorstore.similarity_search_with_score(query, k=5)

    for doc, score in results:

        print("\nDistance:", score)
        print("Content:", doc.page_content)
        print("Video:", doc.metadata.get("title"))
