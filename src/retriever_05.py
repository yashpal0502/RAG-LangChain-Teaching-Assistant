from vectorstore_04 import load_vectorstore


def retrieve_relevant_documents(query, k=10):

    vectorstore = load_vectorstore()

    results = vectorstore.similarity_search_with_score(query, k=k)

    return [doc for doc, distance in results]


# if __name__ == "__main__":

#     retriever = get_retriever()

#     query = "What is Tailwind CSS?"

#     results = retriever.invoke(query)

#     for i, doc in enumerate(results, start=1):
#         print(f"\nResult {i}")
#         print("Content:", doc.page_content)
#         print("Metadata:", doc.metadata)
