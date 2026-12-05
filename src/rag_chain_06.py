from langchain_ollama import ChatOllama

from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from config import LLM_MODEL
from retriever_05 import retrieve_relevant_documents
from context_checker_07 import get_context_evaluator
from vectorstore_04 import load_vectorstore


def create_document_chain():

    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
        You are Simmi, an AI teaching assistant.

        Answer using only the provided course context.

        Do not use pretrained knowledge to fill missing information.

        Explain concepts in simple language.

        If the context does not contain enough information,
        say that it is not available in the course material.

        Context:
        {context}
        """,
            ),
            ("human", "Question: {input}"),
        ]
    )

    return create_stuff_documents_chain(llm, prompt)


def get_sources(documents):

    return [
        {
            "video_title": doc.metadata.get("title"),
            "video_number": doc.metadata.get("number"),
            "start_time": doc.metadata.get("start"),
            "end_time": doc.metadata.get("end"),
        }
        for doc in documents
    ]


def ask_question(query):

    # 1. Retrieve documents
    documents = retrieve_relevant_documents(query, k=10)

    if not documents:
        return {
            "answer": "This information is not available in the provided course material.",
            "context": [],
            "sources": [],
        }

    # 2. Prepare context, including metadata
    context = "\n\n".join(f"""
        Video: {doc.metadata.get('title')}
        Video Number: {doc.metadata.get('number')}
        Start: {doc.metadata.get('start')}
        End: {doc.metadata.get('end')}
        Transcript: {doc.page_content}
        """ for doc in documents)

    # 3. Check context sufficiency
    evaluator = get_context_evaluator()

    try:
        assessment = evaluator.invoke({"question": query, "context": context})

        print("\n--- CONTEXT EVALUATION ---")

        print("Sufficient:", assessment.sufficient)

        print("Reason:", assessment.reason)

        print("--------------------------\n")

    except Exception:
        return {
            "answer": "Unable to verify the retrieved context. Please try again.",
            "context": documents,
            "sources": get_sources(documents),
        }

    if not assessment.sufficient:
        return {
            "answer": "This information is not available in the provided course material.",
            "context": documents,
            "sources": get_sources(documents),
            "reason": assessment.reason,
        }

    # 4. Generate answer
    document_chain = create_document_chain()

    answer = document_chain.invoke({"input": query, "context": documents})

    return {"answer": answer, "context": documents, "sources": get_sources(documents)}


if __name__ == "__main__":

    questions = [
        "What are variables in JavaScript?",
        "Why are loops used in JavaScript?",
        "What are React Hooks?",
        "What does useState provide?",
        "How do we calculate the factorial of 5?",
    ]

    for question in questions:

        print("\n" + "=" * 60)
        print("QUESTION:", question)

        result = ask_question(question)

        print("\nANSWER:")
        print(result["answer"])

        print("\nSOURCES:")
        for source in result["sources"]:
            print(source)


# vectorstore = load_vectorstore()

# questions = [
#     "What are variables in JavaScript?",
#     "Why are loops used in JavaScript?",
#     "What are React Hooks?",
#     "What does useState provide?",
#     "How do we calculate the factorial of 5?",
# ]

# for question in questions:

#     print("\n" + "=" * 70)
#     print("QUESTION:", question)

#     results = vectorstore.similarity_search_with_score(question, k=10)

#     for index, (doc, score) in enumerate(results, start=1):

#         print(f"\nDocument {index}")
#         print("Distance:", score)
#         print("Video:", doc.metadata.get("title"))
#         print("Timestamp:", doc.metadata.get("start"))
#         print("Content:", doc.page_content)
