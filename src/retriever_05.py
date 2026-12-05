from vectorstore_04 import load_vectorstore


from vectorstore_04 import load_vectorstore


def retrieve_relevant_documents(query, k=10, window=10):

    vectorstore = load_vectorstore()

    # Step 1: Semantic retrieval
    results = vectorstore.similarity_search_with_score(query, k=k)

    retrieved_docs = [doc for doc, distance in results]

    expanded_docs = []

    # Step 2: Find neighboring chunks
    for doc in retrieved_docs:

        metadata = doc.metadata

        video_title = metadata.get("title")
        start_time = metadata.get("start", 0)
        end_time = metadata.get("end", 0)

        if not video_title:
            expanded_docs.append(doc)
            continue

        # Fetch documents from the same video
        video_docs = vectorstore.get(
            where={"title": video_title}, include=["documents", "metadatas"]
        )

        # Step 3: Select chunks within the time window
        for content, nearby_metadata in zip(
            video_docs["documents"], video_docs["metadatas"]
        ):

            nearby_start = nearby_metadata.get("start", 0)
            nearby_end = nearby_metadata.get("end", 0)

            if nearby_end >= start_time - window and nearby_start <= end_time + window:

                from langchain_core.documents import Document

                expanded_docs.append(
                    Document(page_content=content, metadata=nearby_metadata)
                )

    # Step 4: Remove duplicates
    unique_docs = []
    seen = set()

    for doc in expanded_docs:

        key = (
            doc.metadata.get("title"),
            doc.metadata.get("start"),
            doc.metadata.get("end"),
        )

        if key not in seen:
            seen.add(key)
            unique_docs.append(doc)

    # Step 5: Sort chronologically
    unique_docs.sort(
        key=lambda doc: (doc.metadata.get("title", ""), doc.metadata.get("start", 0))
    )

    return unique_docs


# docs = retrieve_relevant_documents("What is the difference between let and const?")

# for doc in docs:
#     print("Video:", doc.metadata.get("title"))
#     print("Start:", doc.metadata.get("start"))
#     print("End:", doc.metadata.get("end"))
#     print("Content:", doc.page_content[:150])
#     print("-" * 50)
