from langchain_ollama import ChatOllama

from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from config import LLM_MODEL
from retriever_05 import retrieve_relevant_documents
from context_checker_07 import get_context_evaluator
from context_optimizer_08 import (
    remove_duplicate_documents,
    remove_overlapping_content,
    compress_context,
)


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


def format_timestamp(seconds):
    seconds = int(seconds)

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    return f"{minutes:02d}:{seconds:02d}"


def get_sources(documents):
    sources = []

    for doc in documents:
        metadata = doc.metadata

        sources.append(
            {
                "video_title": metadata.get("title"),
                "video_number": metadata.get("number"),
                "start_time": format_timestamp(metadata.get("start", 0)),
                "end_time": format_timestamp(metadata.get("end", 0)),
                "content": doc.page_content,
            }
        )

    return sources


def ask_question(query):

    # 1. Semantic retrieval + neighboring chunks
    documents = retrieve_relevant_documents(query, k=10)

    if not documents:
        return {
            "answer": "This information is not available in the provided course material.",
            "context": [],
            "sources": [],
        }

    print("After retrieval:", len(documents))

    # 2. Remove exact duplicate documents
    documents = remove_duplicate_documents(documents)

    print("After duplicate removal:", len(documents))

    # 3. Remove repeated sentences
    documents = remove_overlapping_content(documents)

    print("After overlap removal:", len(documents))

    # 4. Batch contextual compression
    documents = compress_context(query, documents, batch_size=10)

    print("After contextual compression:", len(documents))

    if not documents:
        return {
            "answer": "This information is not available in the provided course material.",
            "context": [],
            "sources": [],
        }

    # 5. Prepare context for evaluation
    context = "\n\n".join(f"""
        Video: {doc.metadata.get('title')}
        Video Number: {doc.metadata.get('number')}
        Start: {doc.metadata.get('start')}
        End: {doc.metadata.get('end')}
        Transcript: {doc.page_content}
        """ for doc in documents)

    # 6. Check context sufficiency
    evaluator = get_context_evaluator()

    try:

        assessment = evaluator.invoke({"question": query, "context": context})

        print("\n--- CONTEXT EVALUATION ---")
        print("Sufficient:", assessment.sufficient)
        print("Reason:", assessment.reason)
        print("--------------------------\n")

    except Exception as e:
        print("CONTEXT EVALUATOR ERROR:", repr(e))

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

    # 7. Generate answer
    document_chain = create_document_chain()

    answer = document_chain.invoke({"input": query, "context": documents})

    # 8. Return answer and source references
    return {"answer": answer, "context": documents, "sources": get_sources(documents)}


questions = ["What is the difference between let and const?", "What are React Hooks?"]

for question in questions:

    print("\nQUESTION:", question)

    result = ask_question(question)

    print("\nANSWER:")
    print(result["answer"])
