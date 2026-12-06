import re

from langchain_core.documents import Document

from .vectorstore_04 import load_vectorstore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sort_key(doc):
    """Sort chronologically: by video NUMBER (as an int), then by start time."""
    try:
        number = int(doc.metadata.get("number", 0))
    except (TypeError, ValueError):
        number = 0

    return (number, doc.metadata.get("start", 0))


# ---------------------------------------------------------------------------
# Semantic retrieval (+ neighbouring chunks)
# ---------------------------------------------------------------------------
def retrieve_relevant_documents(query, k=10, window=10):

    vectorstore = load_vectorstore()

    # Step 1: Semantic retrieval
    results = vectorstore.similarity_search_with_score(query, k=k)

    retrieved_docs = [doc for doc, _ in results]

    expanded_docs = []
    video_documents_cache = {}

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
        if video_title not in video_documents_cache:
            video_documents_cache[video_title] = vectorstore.get(
                where={"title": video_title}, include=["documents", "metadatas"]
            )

        video_docs = video_documents_cache[video_title]

        # Step 3: Select chunks within the time window
        for content, nearby_metadata in zip(
            video_docs["documents"], video_docs["metadatas"]
        ):

            nearby_start = nearby_metadata.get("start", 0)
            nearby_end = nearby_metadata.get("end", 0)

            if nearby_end >= start_time - window and nearby_start <= end_time + window:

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

    # Step 5: Sort chronologically (by video number, then start time)
    unique_docs.sort(key=sort_key)

    return unique_docs


# ---------------------------------------------------------------------------
# Keyword (lexical) search - deterministic, no LLM involved
# ---------------------------------------------------------------------------
STOPWORDS = {
    # grammar words
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "do",
    "does",
    "did",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "from",
    "by",
    "with",
    "about",
    "and",
    "or",
    "it",
    "this",
    "that",
    "these",
    "those",
    "me",
    "my",
    "i",
    "you",
    "we",
    "they",
    "he",
    "she",
    "his",
    "her",
    "their",
    "our",
    "can",
    "could",
    "will",
    "would",
    "should",
    "has",
    "have",
    "had",
    "as",
    "into",
    "than",
    # question words
    "what",
    "which",
    "who",
    "whom",
    "when",
    "where",
    "why",
    "how",
    "whats",
    # words that describe the QUESTION, not the topic
    "timestamp",
    "timestamps",
    "time",
    "instructor",
    "teacher",
    "teach",
    "teaches",
    "taught",
    "introduce",
    "introduces",
    "introduced",
    "introduction",
    "first",
    "earliest",
    "begin",
    "begins",
    "start",
    "starts",
    "started",
    "mention",
    "mentions",
    "mentioned",
    "explain",
    "explains",
    "explained",
    "course",
    "video",
    "videos",
    "lecture",
    "tutorial",
    "topic",
    "part",
    "tell",
    "show",
    "give",
    "please",
    "much",
    "many",
    "lets",
    "let's",
    "difference",
    "differences",
    "between",
    "versus",
    "meaning",
    "mean",
    "means",
    "use",
    "used",
    "uses",
    "using",
    "work",
    "works",
    "example",
    "examples",
}

_all_documents_cache = None


def load_all_documents():
    """Loads every chunk from the vector store once and caches it."""
    global _all_documents_cache

    if _all_documents_cache is None:
        vectorstore = load_vectorstore()
        data = vectorstore.get(include=["documents", "metadatas"])

        _all_documents_cache = [
            Document(page_content=content, metadata=metadata)
            for content, metadata in zip(data["documents"], data["metadatas"])
        ]

    return _all_documents_cache


def _term_pattern(term):
    # Longer terms match as a prefix ("tailwind" also matches "tailwindcss"),
    # short terms must be whole words ("let" must not match "letter").
    escaped = re.escape(term)
    if len(term) >= 5:
        return re.compile(r"\b" + escaped, re.IGNORECASE)
    return re.compile(r"\b" + escaped + r"\b", re.IGNORECASE)


def extract_topic_term(query, documents):
    """
    Picks the most distinctive word of the question: the word that appears in
    the FEWEST chunks (but at least once). For
    "At what timestamp does the instructor introduce Tailwind CSS?"
    that is "tailwind" ("css" appears in many more chunks).
    """
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9\.\+#]*", query.lower())
    terms = [t for t in dict.fromkeys(tokens) if t not in STOPWORDS and len(t) > 2]

    best_term = None
    best_count = None

    for term in terms:
        pattern = _term_pattern(term)
        count = sum(1 for d in documents if pattern.search(d.page_content))

        if count == 0:
            continue

        if best_count is None or count < best_count:
            best_term, best_count = term, count

    return best_term


def keyword_search(query):
    """
    Returns (term, chunks) where chunks are ALL chunks that mention the most
    distinctive word of the query, sorted chronologically.
    Returns (None, []) if no usable word is found.
    """
    documents = load_all_documents()

    term = extract_topic_term(query, documents)

    if not term:
        return None, []

    pattern = _term_pattern(term)

    matches = [d for d in documents if pattern.search(d.page_content)]
    matches.sort(key=sort_key)

    return term, matches
