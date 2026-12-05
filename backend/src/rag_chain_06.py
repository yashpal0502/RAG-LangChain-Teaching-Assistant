import re

from langchain_ollama import ChatOllama

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from .config import LLM_MODEL
from .retriever_05 import retrieve_relevant_documents, keyword_search, sort_key
from .context_checker_07 import get_context_evaluator
from .context_optimizer_08 import (
    remove_duplicate_documents,
    remove_overlapping_content,
    compress_context,
)

NOT_AVAILABLE_MESSAGE = (
    "This information is not available in the provided course material."
)

# Questions about WHEN / WHERE something is taught are answered by code,
# not by the small LLM (which picks wrong timestamps and drops chunks).
LOCATION_OR_TIME_PATTERN = re.compile(
    r"\b(when|timestamps?|what time|at what time|earliest|introduc\w*|"
    r"where|which video|what video|first time|first mention\w*|first taught)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# One single template used for BOTH the evaluator and the answer generator.
# ---------------------------------------------------------------------------
DOCUMENT_TEMPLATE = (
    "Video Number: {number}\n"
    "Video Title: {title}\n"
    "Timestamp: {start_fmt} - {end_fmt}\n"
    "Transcript: {page_content}\n"
)


def format_timestamp(seconds):
    seconds = int(seconds)

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    return f"{minutes:02d}:{seconds:02d}"


def add_formatted_times(documents):
    """
    Returns copies of the documents whose metadata also contains
    human readable `start_fmt` / `end_fmt` values (mm:ss or hh:mm:ss),
    plus safe defaults for number / title.
    """
    prepared = []

    for doc in documents:
        metadata = dict(doc.metadata)

        metadata.setdefault("number", "N/A")
        metadata.setdefault("title", "Unknown")

        metadata["start_fmt"] = format_timestamp(metadata.get("start", 0))
        metadata["end_fmt"] = format_timestamp(metadata.get("end", 0))

        prepared.append(Document(page_content=doc.page_content, metadata=metadata))

    return prepared


def format_context_for_evaluator(documents):
    """Builds the evaluator context with the SAME template the generator uses."""
    return "\n\n".join(
        DOCUMENT_TEMPLATE.format(page_content=doc.page_content, **doc.metadata)
        for doc in documents
    )


def create_document_chain():

    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are Simmi, an AI teaching assistant.

Answer using only the provided course context.

Do not use pretrained knowledge to fill missing information.

Explain concepts in simple language.

Each piece of context contains the Video Number, Video Title,
Timestamp (start - end) and the Transcript.

If the question asks WHERE something is taught, answer with the
Video Number and Video Title.

If the question asks WHEN something is taught or introduced, answer with the
Video Number, Video Title and the Timestamp from the context.
Never invent timestamps. Only use the ones given in the context.

If the context does not contain enough information,
say that it is not available in the course material.

Context:
{context}""",
            ),
            ("human", "Question: {input}"),
        ]
    )

    # Without this, create_stuff_documents_chain only puts `page_content`
    # in the prompt and the LLM never sees the metadata.
    document_prompt = PromptTemplate.from_template(DOCUMENT_TEMPLATE)

    return create_stuff_documents_chain(
        llm,
        prompt,
        document_prompt=document_prompt,
    )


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


# ---------------------------------------------------------------------------
# Deterministic answer for "WHEN / WHERE / INTRODUCE" questions
# ---------------------------------------------------------------------------
def answer_location_or_time_question(query):
    """
    Finds every chunk that mentions the topic, sorts them chronologically and
    builds the answer in plain Python. Returns None if this is not a
    when/where question or if no keyword match is found (the normal LLM
    pipeline then takes over).
    """
    if not LOCATION_OR_TIME_PATTERN.search(query):
        return None

    term, matches = keyword_search(query)

    if not matches:
        return None

    print(f"Keyword search: '{term}' found in {len(matches)} chunks")

    earliest = matches[0]
    meta = earliest.metadata

    lines = [
        f'The earliest mention of "{term}" in the provided course material is in '
        f"Video {meta.get('number')} ({meta.get('title')}) at "
        f"{format_timestamp(meta.get('start', 0))} - {format_timestamp(meta.get('end', 0))}:",
        f'"{earliest.page_content.strip()}"',
    ]

    # Other mentions (next 3 chronologically)
    others = matches[1:4]

    if others:
        lines.append("")
        lines.append("Other mentions:")

        for doc in others:
            m = doc.metadata
            lines.append(
                f"- Video {m.get('number')} at {format_timestamp(m.get('start', 0))}: "
                f'"{doc.page_content.strip()}"'
            )

    # Which videos mention it
    video_counts = {}

    for doc in matches:
        key = (doc.metadata.get("number"), doc.metadata.get("title"))
        video_counts[key] = video_counts.get(key, 0) + 1

    lines.append("")
    lines.append(
        "Mentioned in: "
        + "; ".join(
            f"Video {number} - {title} ({count} mention{'s' if count > 1 else ''})"
            for (number, title), count in sorted(
                video_counts.items(), key=lambda item: int(item[0][0])
            )
        )
    )

    lines.append("")
    lines.append(
        "Note: this is the earliest mention found in the transcripts provided here. "
        "If the topic was first taught in a video that is not included, "
        "the real introduction may be earlier."
    )

    return {
        "answer": "\n".join(lines),
        "context": matches,
        "sources": get_sources(matches[:5]),
    }


def ask_question(query):

    # 0. WHEN / WHERE / INTRODUCE questions: answered deterministically
    direct_result = answer_location_or_time_question(query)

    if direct_result:
        return direct_result

    # 1. Semantic retrieval + neighboring chunks
    documents = retrieve_relevant_documents(query, k=10)

    if not documents:
        return {
            "answer": NOT_AVAILABLE_MESSAGE,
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
            "answer": NOT_AVAILABLE_MESSAGE,
            "context": [],
            "sources": [],
        }

    # 5. Prepare documents: sorted chronologically + readable timestamps.
    #    The same prepared documents go to the evaluator AND the generator.
    documents = sorted(documents, key=sort_key)

    prepared_documents = add_formatted_times(documents)

    context = format_context_for_evaluator(prepared_documents)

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
            "answer": NOT_AVAILABLE_MESSAGE,
            "context": documents,
            "sources": get_sources(documents),
            "reason": assessment.reason,
        }

    # 7. Generate answer (LLM sees video number, title, timestamps + transcript)
    document_chain = create_document_chain()

    answer = document_chain.invoke({"input": query, "context": prepared_documents})

    # 8. Return answer and source references
    return {
        "answer": answer,
        "context": documents,
        "sources": get_sources(documents),
    }


# questions = ["At what timestamp does the instructor introduce Tailwind CSS?"]

# for question in questions:

#     print("\nQUESTION:", question)

#     result = ask_question(question)

#     print("\nANSWER:")
#     print(result["answer"])
