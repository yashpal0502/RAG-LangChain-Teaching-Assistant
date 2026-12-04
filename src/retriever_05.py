from vectorstore_04 import load_vectorstore
from langchain_core.runnables import RunnableLambda


def get_retriever():
    vectorstore = load_vectorstore()

    retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": 5}
    )

    return retriever


def retrieve_relevant_documents(query, threshold=0.60):

    vectorstore = load_vectorstore()

    results = vectorstore.similarity_search_with_score(query, k=5)

    relevant_docs = []

    for doc, distance in results:

        if distance <= threshold:

            relevant_docs.append(doc)

    return relevant_docs


def get_filtered_retriever(threshold=0.60):

    def retrieve(inputs):

        query = inputs["input"]

        documents = retrieve_relevant_documents(query, threshold=threshold)

        return documents

    return RunnableLambda(retrieve)


# if __name__ == "__main__":

#     retriever = get_retriever()

#     query = "What is Tailwind CSS?"

#     results = retriever.invoke(query)

#     for i, doc in enumerate(results, start=1):
#         print(f"\nResult {i}")
#         print("Content:", doc.page_content)
#         print("Metadata:", doc.metadata)


queries = [
    "What is Tailwind CSS?",
    "Compare Tailwind CSS with Bootstrap.",
    "Explain quantum computing.",
]

for query in queries:

    print("\nQUESTION:", query)

    docs = retrieve_relevant_documents(query, threshold=0.60)

    if not docs:
        print("No relevant information found.")

    for doc in docs:
        print("-", doc.page_content)
