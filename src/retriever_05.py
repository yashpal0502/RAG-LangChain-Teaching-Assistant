from vectorstore_04 import load_vectorstore


def get_retriever():
    vectorstore = load_vectorstore()

    retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": 5}
    )

    return retriever


if __name__ == "__main__":

    retriever = get_retriever()

    query = "What is Tailwind CSS?"

    results = retriever.invoke(query)

    for i, doc in enumerate(results, start=1):
        print(f"\nResult {i}")
        print("Content:", doc.page_content)
        print("Metadata:", doc.metadata)


