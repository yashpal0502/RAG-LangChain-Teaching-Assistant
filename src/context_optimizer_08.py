import re
from langchain_ollama import ChatOllama
from config import LLM_MODEL

from retriever_05 import retrieve_relevant_documents


def remove_duplicate_documents(documents):

    unique_docs = []
    seen = set()

    for doc in documents:

        content = doc.page_content.strip()

        if content not in seen:
            seen.add(content)
            unique_docs.append(doc)

    return unique_docs


def remove_overlapping_content(documents):

    optimized_docs = []
    seen_sentences = set()

    for doc in documents:

        sentences = re.split(r"(?<=[.!?])\s+", doc.page_content.strip())

        unique_sentences = []

        for sentence in sentences:

            normalized = sentence.strip().lower()

            if normalized and normalized not in seen_sentences:

                seen_sentences.add(normalized)
                unique_sentences.append(sentence.strip())

        if unique_sentences:

            new_content = " ".join(unique_sentences)

            from langchain_core.documents import Document

            optimized_docs.append(
                Document(page_content=new_content, metadata=doc.metadata)
            )

    return optimized_docs


def compress_context(query, documents, batch_size=10):

    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    compressed_docs = []

    # Process documents in batches
    for i in range(0, len(documents), batch_size):

        batch = documents[i : i + batch_size]

        # Assign IDs to documents
        context = ""

        for doc_id, doc in enumerate(batch, start=1):

            context += f"""
            DOCUMENT ID: {doc_id}
            VIDEO: {doc.metadata.get('title')}
            CONTENT: {doc.page_content}

            """

        prompt = f"""
        You are a document relevance evaluator.

        USER QUESTION:
        {query}

        RETRIEVED DOCUMENTS:
        {context}

        TASK:
        Identify which documents contain information useful
        for answering the user's question.

        RULES:
        1. Select directly or partially relevant documents.
        2. Do not select unrelated documents.
        3. Do not generate new information.
        4. Return ONLY the relevant document IDs.
        5. Use this exact format:

        RELEVANT: 1, 3, 5

        If no documents are relevant, return:

        RELEVANT: NONE
        """

        print(
            f"Processing batch "
            f"{i // batch_size + 1}/"
            f"{(len(documents) + batch_size - 1) // batch_size}"
        )

        response = llm.invoke(prompt)

        output = response.content.strip()

        # Extract relevant document IDs
        match = re.search(r"RELEVANT:\s*(.*)", output, re.IGNORECASE)

        # If response format is invalid, retain the batch
        # rather than accidentally losing useful documents.
        if not match:
            compressed_docs.extend(batch)
            continue

        result = match.group(1).strip()

        if result.upper() == "NONE":
            continue

        ids = re.findall(r"\d+", result)

        for doc_id in ids:

            doc_id = int(doc_id)

            if 1 <= doc_id <= len(batch):
                compressed_docs.append(batch[doc_id - 1])

    return compressed_docs


# query = "What is the difference between let and const?"

# docs = retrieve_relevant_documents(query, k=10)

# print("Before compression:", len(docs))


# compressed_docs = compress_context(query, docs)

# print("After compression:", len(compressed_docs))


# for doc in compressed_docs:

#     print("\nContent:", doc.page_content)
#     print("Video:", doc.metadata.get("title"))
#     print("Start:", doc.metadata.get("start"))

#     print("-" * 50)

# print("Before compression:", len(docs))
# print("After compression:", len(compressed_docs))
# print("Documents removed:", len(docs) - len(compressed_docs))
