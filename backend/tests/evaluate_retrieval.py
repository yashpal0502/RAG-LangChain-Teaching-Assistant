import json
import sys
from pathlib import Path
from collections import defaultdict

# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BACKEND_DIR = PROJECT_ROOT / "backend"

DATASET_PATH = BACKEND_DIR / "evaluation_dataset.json"

sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.vectorstore_04 import load_vectorstore
from backend.src.retriever_05 import keyword_search

# --------------------------------------------------
# Configuration
# --------------------------------------------------

K = 5


# --------------------------------------------------
# Load evaluation dataset
# --------------------------------------------------

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)


# --------------------------------------------------
# Helpers
# --------------------------------------------------


def normalize_video_number(number):
    return str(number).zfill(3)


def is_relevant(doc, relevant_sources):

    metadata = doc.metadata

    doc_video = normalize_video_number(metadata.get("number", ""))

    doc_start = float(metadata.get("start", 0))
    doc_end = float(metadata.get("end", 0))

    for source in relevant_sources:

        source_video = normalize_video_number(source["video_number"])

        source_start = float(source["start"])
        source_end = float(source["end"])

        if (
            doc_video == source_video
            and doc_start <= source_end
            and doc_end >= source_start
        ):
            return True

    return False


def get_relevant_documents(all_documents, relevant_sources):

    return [doc for doc in all_documents if is_relevant(doc, relevant_sources)]


# --------------------------------------------------
# Semantic retrieval evaluation
# --------------------------------------------------


def evaluate_semantic_retrieval(vectorstore, all_documents):

    results = []

    semantic_categories = {
        "conceptual",
        "factual",
        "comparison",
        "procedural",
        "course_navigation",
    }

    questions = [
        item
        for item in evaluation_data
        if item["category"] in semantic_categories and item["relevant_sources"]
    ]

    for item in questions:

        query = item["question"]
        relevant_sources = item["relevant_sources"]

        # Ground-truth relevant chunks
        ground_truth = get_relevant_documents(all_documents, relevant_sources)

        # Original ranked semantic retrieval
        search_results = vectorstore.similarity_search_with_score(query, k=K)

        retrieved_docs = [doc for doc, score in search_results]

        relevant_retrieved = [
            doc for doc in retrieved_docs if is_relevant(doc, relevant_sources)
        ]

        # Precision@K
        precision = len(relevant_retrieved) / K

        # Recall@K
        recall = len(relevant_retrieved) / len(ground_truth) if ground_truth else 0

        # Reciprocal Rank
        reciprocal_rank = 0

        for rank, doc in enumerate(retrieved_docs, start=1):

            if is_relevant(doc, relevant_sources):

                reciprocal_rank = 1 / rank
                break

        # Hit Rate@K
        hit = 1 if relevant_retrieved else 0

        results.append(
            {
                "id": item["id"],
                "question": query,
                "relevant_chunks": len(ground_truth),
                "retrieved_relevant": len(relevant_retrieved),
                "precision@5": precision,
                "recall@5": recall,
                "reciprocal_rank@5": reciprocal_rank,
                "hit@5": hit,
            }
        )

        print(f"\n{item['id']}: {query}")
        print(f"Relevant chunks: {len(ground_truth)}")
        print(f"Retrieved relevant: {len(relevant_retrieved)}")
        print(f"Precision@5: {precision:.3f}")
        print(f"Recall@5: {recall:.3f}")
        print(f"Reciprocal Rank: {reciprocal_rank:.3f}")
        print(f"Hit@5: {hit}")

    return results


# --------------------------------------------------
# Keyword retrieval evaluation
# --------------------------------------------------


def evaluate_keyword_retrieval():

    results = []

    questions = [
        item
        for item in evaluation_data
        if item["category"] == "navigation" and item["relevant_sources"]
    ]

    for item in questions:

        query = item["question"]
        relevant_sources = item["relevant_sources"]

        term, matches = keyword_search(query)

        relevant_matches = [
            doc for doc in matches if is_relevant(doc, relevant_sources)
        ]

        keyword_hit = bool(relevant_matches)

        earliest_source_correct = bool(matches) and is_relevant(
            matches[0], relevant_sources
        )

        results.append(
            {
                "id": item["id"],
                "question": query,
                "keyword": term,
                "total_matches": len(matches),
                "relevant_matches": len(relevant_matches),
                "keyword_hit": int(keyword_hit),
                "earliest_source_correct": int(earliest_source_correct),
            }
        )

        print(f"\n{item['id']}: {query}")
        print(f"Extracted keyword: {term}")
        print(f"Total matches: {len(matches)}")
        print(f"Relevant matches: {len(relevant_matches)}")
        print(f"Keyword hit: {keyword_hit}")
        print(f"Earliest source correct: {earliest_source_correct}")

    return results


# --------------------------------------------------
# Calculate aggregate metrics
# --------------------------------------------------


def print_semantic_summary(results):

    if not results:
        print("No semantic evaluation results found.")
        return

    total = len(results)

    precision = sum(r["precision@5"] for r in results) / total

    recall = sum(r["recall@5"] for r in results) / total

    mrr = sum(r["reciprocal_rank@5"] for r in results) / total

    hit_rate = sum(r["hit@5"] for r in results) / total

    print("\n========== SEMANTIC RETRIEVAL RESULTS ==========")

    print(f"Evaluated questions: {total}")
    print(f"Precision@5: {precision:.4f}")
    print(f"Recall@5: {recall:.4f}")
    print(f"MRR@5: {mrr:.4f}")
    print(f"Hit Rate@5: {hit_rate:.4f}")


def print_keyword_summary(results):

    if not results:
        print("No keyword evaluation results found.")
        return

    total = len(results)

    hit_rate = sum(r["keyword_hit"] for r in results) / total

    earliest_accuracy = sum(r["earliest_source_correct"] for r in results) / total

    print("\n========== KEYWORD RETRIEVAL RESULTS ==========")

    print(f"Evaluated questions: {total}")
    print(f"Keyword Hit Rate: {hit_rate:.4f}")
    print(f"Earliest Source Accuracy: {earliest_accuracy:.4f}")


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    print("Loading ChromaDB...")

    vectorstore = load_vectorstore()

    all_data = vectorstore.get(include=["documents", "metadatas"])

    all_documents = [
        __import__("langchain_core.documents", fromlist=["Document"]).Document(
            page_content=content, metadata=metadata
        )
        for content, metadata in zip(all_data["documents"], all_data["metadatas"])
    ]

    print(f"Total documents: {len(all_documents)}")

    semantic_results = evaluate_semantic_retrieval(vectorstore, all_documents)

    keyword_results = evaluate_keyword_retrieval()

    print_semantic_summary(semantic_results)

    print_keyword_summary(keyword_results)

    # Save detailed results
    output_path = BACKEND_DIR / "tests" / "retrieval_results.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            {
                "semantic_results": semantic_results,
                "keyword_results": keyword_results,
            },
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nResults saved to: {output_path}")
