import json
import sys
from pathlib import Path

from langchain_core.documents import Document

# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
DATASET_PATH = BACKEND_DIR / "evaluation_dataset.json"

sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.vectorstore_04 import load_vectorstore
from backend.src.retriever_05 import retrieve_relevant_documents
from backend.src.context_optimizer_08 import (
    remove_duplicate_documents,
    remove_overlapping_content,
    compress_context,
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASELINE_K = 5
OPTIMIZED_RETRIEVER_K = 10
WINDOW_SECONDS = 10

SEMANTIC_CATEGORIES = {
    "conceptual",
    "factual",
    "comparison",
    "procedural",
    "course_navigation",
}

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)


# --------------------------------------------------
# Evaluation helpers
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


def calculate_set_metrics(retrieved_docs, relevant_sources, ground_truth_count):
    """Metrics for the final optimized document set (which is variable-sized)."""

    relevant_docs = [
        doc for doc in retrieved_docs if is_relevant(doc, relevant_sources)
    ]

    retrieved_count = len(retrieved_docs)
    relevant_retrieved_count = len(relevant_docs)

    precision = relevant_retrieved_count / retrieved_count if retrieved_count else 0.0
    recall = (
        relevant_retrieved_count / ground_truth_count if ground_truth_count else 0.0
    )
    hit = int(relevant_retrieved_count > 0)

    return {
        "retrieved_documents": retrieved_count,
        "retrieved_relevant": relevant_retrieved_count,
        "precision_optimized": precision,
        "recall_optimized": recall,
        "hit_optimized": hit,
    }


def calculate_mrr_at_k(ranked_docs, relevant_sources):
    """MRR is calculated on the original similarity-ranked top-K list."""

    for rank, doc in enumerate(ranked_docs, start=1):
        if is_relevant(doc, relevant_sources):
            return 1 / rank
    return 0.0


# --------------------------------------------------
# Optimized semantic retrieval evaluation
# --------------------------------------------------


def evaluate_optimized_retrieval(vectorstore, all_documents):
    results = []

    questions = [
        item
        for item in evaluation_data
        if item["category"] in SEMANTIC_CATEGORIES and item["relevant_sources"]
    ]

    for item in questions:
        query = item["question"]
        relevant_sources = item["relevant_sources"]

        ground_truth = get_relevant_documents(all_documents, relevant_sources)

        # Keep MRR comparable with Experiment A:
        # raw Chroma similarity-ranked top 5.
        baseline_ranked_results = vectorstore.similarity_search_with_score(
            query, k=BASELINE_K
        )
        baseline_ranked_docs = [doc for doc, score in baseline_ranked_results]
        mrr_at_5 = calculate_mrr_at_k(baseline_ranked_docs, relevant_sources)

        # Experiment B: complete optimized retrieval pipeline.
        initial_docs = retrieve_relevant_documents(
            query,
            k=OPTIMIZED_RETRIEVER_K,
            window=WINDOW_SECONDS,
        )
        after_deduplication = remove_duplicate_documents(initial_docs)
        after_overlap_removal = remove_overlapping_content(after_deduplication)
        final_docs = compress_context(
            query,
            after_overlap_removal,
            batch_size=10,
        )

        metrics = calculate_set_metrics(
            final_docs,
            relevant_sources,
            len(ground_truth),
        )

        initial_count = len(initial_docs)
        final_count = len(final_docs)
        reduction_count = initial_count - final_count
        reduction_percentage = (
            (reduction_count / initial_count) * 100 if initial_count else 0.0
        )

        result = {
            "id": item["id"],
            "question": query,
            "ground_truth_relevant_chunks": len(ground_truth),
            "initial_retrieved_documents": initial_count,
            "after_deduplication": len(after_deduplication),
            "after_overlap_removal": len(after_overlap_removal),
            "final_compressed_documents": final_count,
            **metrics,
            "mrr@5_raw_similarity": mrr_at_5,
            "documents_removed": reduction_count,
            "context_reduction_percentage": reduction_percentage,
        }
        results.append(result)

        print(f"\n{item['id']}: {query}")
        print(f"Ground-truth relevant chunks: {len(ground_truth)}")
        print(f"Initial expanded documents: {initial_count}")
        print(f"After duplicate removal: {len(after_deduplication)}")
        print(f"After overlap removal: {len(after_overlap_removal)}")
        print(f"After LLM compression: {final_count}")
        print("Relevant documents retained: " f"{metrics['retrieved_relevant']}")
        print("Precision (final set): " f"{metrics['precision_optimized']:.3f}")
        print("Recall (final set): " f"{metrics['recall_optimized']:.3f}")
        print(f"MRR@5 (raw similarity): {mrr_at_5:.3f}")
        print(f"Hit: {metrics['hit_optimized']}")
        print(f"Context reduction: {reduction_percentage:.2f}%")

    return results


# --------------------------------------------------
# Aggregate results
# --------------------------------------------------


def print_summary(results):
    if not results:
        print("No optimized semantic evaluation results found.")
        return

    total = len(results)

    avg_precision = sum(row["precision_optimized"] for row in results) / total
    avg_recall = sum(row["recall_optimized"] for row in results) / total
    mrr = sum(row["mrr@5_raw_similarity"] for row in results) / total
    hit_rate = sum(row["hit_optimized"] for row in results) / total
    avg_reduction = sum(row["context_reduction_percentage"] for row in results) / total

    print("\n========== EXPERIMENT B: OPTIMIZED RETRIEVAL ==========")
    print(f"Evaluated questions: {total}")
    print(f"Mean precision (final set): {avg_precision:.4f}")
    print(f"Mean recall (final set): {avg_recall:.4f}")
    print(f"MRR@5 (raw similarity ranking): {mrr:.4f}")
    print(f"Hit rate (final set): {hit_rate:.4f}")
    print(f"Mean context reduction: {avg_reduction:.2f}%")


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":
    print("Loading ChromaDB...")
    vectorstore = load_vectorstore()

    all_data = vectorstore.get(include=["documents", "metadatas"])
    all_documents = [
        Document(page_content=content, metadata=metadata)
        for content, metadata in zip(all_data["documents"], all_data["metadatas"])
    ]

    print(f"Total vectorstore documents: {len(all_documents)}")
    print("\nRunning Experiment B: optimized retrieval...")

    optimized_results = evaluate_optimized_retrieval(vectorstore, all_documents)
    print_summary(optimized_results)

    output_path = BACKEND_DIR / "tests" / "optimized_retrieval_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "experiment": "B - Optimized retrieval",
                "configuration": {
                    "baseline_mrr_k": BASELINE_K,
                    "optimized_retriever_k": OPTIMIZED_RETRIEVER_K,
                    "window_seconds": WINDOW_SECONDS,
                    "compression_batch_size": 10,
                },
                "results": optimized_results,
            },
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nDetailed results saved to: {output_path}")
