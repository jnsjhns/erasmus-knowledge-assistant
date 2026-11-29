import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

SILVER_STANDARD_DIR = ROOT / "data" / "evaluation" / "silver_standard"
RESULTS_DIRS = {
    "bm25": ROOT / "results" / "bm25",
    "bm25_unboosted": ROOT / "results" / "bm25_unboosted",
    "semantic": ROOT / "results" / "semantic",
    "semantic_chunked": ROOT / "results" / "semantic_chunked",
    "semantic_question_chunked": ROOT / "results" / "semantic_question_chunked",
    "semantic_sentence_chunked": ROOT / "results" / "semantic_sentence_chunked",
    "semantic_chunked_information_need": ROOT / "results" / "semantic_chunked_information_need",
    "semantic_question_chunked_information_need": ROOT / "results" / "semantic_question_chunked_information_need",
    "semantic_sentence_chunked_information_need": ROOT / "results" / "semantic_sentence_chunked_information_need",
}
METRICS_FILES = {
    "bm25": ROOT / "results" / "metrics" / "bm25_metrics.json",
    "bm25_unboosted": ROOT / "results" / "metrics" / "bm25_unboosted_metrics.json",
    "semantic": ROOT / "results" / "metrics" / "semantic_metrics.json",
    "semantic_chunked": ROOT / "results" / "metrics" / "semantic_chunked_metrics.json",
    "semantic_question_chunked": ROOT / "results" / "metrics" / "semantic_question_chunked_metrics.json",
    "semantic_sentence_chunked": ROOT / "results" / "metrics" / "semantic_sentence_chunked_metrics.json",
    "semantic_chunked_information_need": ROOT / "results" / "metrics" / "semantic_chunked_information_need_metrics.json",
    "semantic_question_chunked_information_need": ROOT / "results" / "metrics" / "semantic_question_chunked_information_need_metrics.json",
    "semantic_sentence_chunked_information_need": ROOT / "results" / "metrics" / "semantic_sentence_chunked_information_need_metrics.json",
}

K = 10
RELEVANT_THRESHOLD = 3


def load_json(path: Path) -> dict:
    """Load a JSON file using UTF-8 encoding."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_dcg(relevance_scores: list[int]) -> float:
    """
    Calculate DCG@K using exponential gain:
    gain = 2^relevance - 1.
    """
    return sum(
        (2 ** relevance - 1) / math.log2(rank + 1)
        for rank, relevance in enumerate(relevance_scores[:K], start=1)
    )


def get_document_ids(search_result: dict) -> list[str]:
    """
    Read document IDs from the 'results' field.
    Use at most the first K results.
    """
    return [
        result["document_id"]
        for result in search_result.get("results", [])[:K]
    ]


def calculate_metrics(silver_standard: dict, search_result: dict) -> dict:
    """
    Compare a search top-K ranking with a query's Silver Standard.
    Documents not listed in the Silver Standard implicitly receive
    a relevance score of 0.
    """
    judgments = {
        item["document_id"]: item["relevance_score"]
        for item in silver_standard.get("results", [])
    }

    retrieved_document_ids = get_document_ids(search_result)

    retrieved_relevance_scores = [
        judgments.get(document_id, 0)
        for document_id in retrieved_document_ids
    ]

    # For true @10 metrics, treat missing results as non-relevant
    # and assign them a relevance score of 0.
    retrieved_relevance_scores.extend(
        [0] * (K - len(retrieved_relevance_scores))
    )

    relevant_document_ids = {
        document_id
        for document_id, relevance_score in judgments.items()
        if relevance_score >= RELEVANT_THRESHOLD
    }

    if not relevant_document_ids:
        return {
            "query_id": silver_standard["query_id"],
            "query": silver_standard["query"],
            "evaluation_status": "excluded_no_relevant_judgments",
            "num_retrieved": len(retrieved_document_ids),
            "num_relevant_in_corpus": 0,
            "relevant_retrieved_at_10": 0,
            "retrieved_document_ids_at_10": retrieved_document_ids,
            "retrieved_relevance_scores_at_10": retrieved_relevance_scores,
            "precision_at_10": None,
            "recall_at_10": None,
            "mrr_at_10": None,
            "dcg_at_10": None,
            "idcg_at_10": None,
            "ndcg_at_10": None,
        }

    retrieved_relevant_document_ids = {
        document_id
        for document_id, relevance_score in zip(
            retrieved_document_ids,
            retrieved_relevance_scores
        )
        if relevance_score >= RELEVANT_THRESHOLD
    }

    relevant_retrieved_count = len(retrieved_relevant_document_ids)

    precision_at_10 = relevant_retrieved_count / K

    recall_at_10 = (
        relevant_retrieved_count / len(relevant_document_ids)
        if relevant_document_ids
        else None
    )

    first_relevant_rank = next(
        (
            rank
            for rank, relevance_score in enumerate(
                retrieved_relevance_scores,
                start=1
            )
            if relevance_score >= RELEVANT_THRESHOLD
        ),
        None,
    )

    mrr_at_10 = (
        1 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
    )

    dcg_at_10 = calculate_dcg(retrieved_relevance_scores)

    ideal_relevance_scores = sorted(
        judgments.values(),
        reverse=True
    )[:K]

    ideal_relevance_scores.extend(
        [0] * (K - len(ideal_relevance_scores))
    )

    idcg_at_10 = calculate_dcg(ideal_relevance_scores)

    ndcg_at_10 = (
        dcg_at_10 / idcg_at_10
        if idcg_at_10 > 0
        else 0.0
    )

    return {
        "query_id": silver_standard["query_id"],
        "query": silver_standard["query"],
        "evaluation_status": "included",
        "num_retrieved": len(retrieved_document_ids),
        "num_relevant_in_corpus": len(relevant_document_ids),
        "relevant_retrieved_at_10": relevant_retrieved_count,
        "retrieved_document_ids_at_10": retrieved_document_ids,
        "retrieved_relevance_scores_at_10": retrieved_relevance_scores,
        "precision_at_10": precision_at_10,
        "recall_at_10": recall_at_10,
        "mrr_at_10": mrr_at_10,
        "dcg_at_10": dcg_at_10,
        "idcg_at_10": idcg_at_10,
        "ndcg_at_10": ndcg_at_10,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate search results against the Silver Standard."
    )
    parser.add_argument(
        "--retriever",
        choices=RESULTS_DIRS,
        default="bm25",
        help="Retriever to evaluate (default: bm25).",
    )
    args = parser.parse_args()

    retriever = args.retriever
    results_dir = RESULTS_DIRS[retriever]
    metrics_file = METRICS_FILES[retriever]

    if not SILVER_STANDARD_DIR.exists():
        raise FileNotFoundError(
            f"Silver Standard directory not found: {SILVER_STANDARD_DIR}"
        )

    if not results_dir.exists():
        raise FileNotFoundError(
            f"{retriever} results directory not found: {results_dir}"
        )

    silver_files = sorted(SILVER_STANDARD_DIR.glob("Q*.json"))

    if not silver_files:
        raise FileNotFoundError(
            f"No Silver Standard files found in {SILVER_STANDARD_DIR}."
        )

    all_metrics = []
    missing_results = []

    for silver_file in silver_files:
        silver_standard = load_json(silver_file)
        query_id = silver_standard["query_id"]

        result_file = results_dir / f"{retriever}_{query_id.lower()}_top20.json"

        if not result_file.exists():
            print(f"No {retriever} result for {query_id}: {result_file.name}")
            missing_results.append(query_id)
            continue

        search_result = load_json(result_file)

        metrics = calculate_metrics(silver_standard, search_result)
        all_metrics.append(metrics)

        if metrics["evaluation_status"] != "included":
            print(
                f"{query_id}: excluded "
                "(no relevant Silver Standard judgments)"
            )
            continue

        recall_display = (
            f"{metrics['recall_at_10']:.4f}"
            if metrics["recall_at_10"] is not None
            else "n/a"
        )
        print(
            f"{query_id}: "
            f"nDCG@10={metrics['ndcg_at_10']:.4f}, "
            f"P@10={metrics['precision_at_10']:.4f}, "
            f"R@10={recall_display}, "
            f"MRR@10={metrics['mrr_at_10']:.4f}"
        )

    if not all_metrics:
        raise ValueError(
            f"No {retriever} results could be evaluated against the Silver Standard."
        )

    evaluated_metrics = [
        item for item in all_metrics
        if item["evaluation_status"] == "included"
    ]

    if not evaluated_metrics:
        raise ValueError(
            "No queries have relevant Silver Standard judgments."
        )

    mean_ndcg_at_10 = sum(
        item["ndcg_at_10"] for item in evaluated_metrics
    ) / len(evaluated_metrics)

    mean_precision_at_10 = sum(
        item["precision_at_10"] for item in evaluated_metrics
    ) / len(evaluated_metrics)

    mean_recall_at_10 = sum(
        item["recall_at_10"] for item in evaluated_metrics
    ) / len(evaluated_metrics)

    mean_mrr_at_10 = sum(
        item["mrr_at_10"] for item in evaluated_metrics
    ) / len(evaluated_metrics)

    excluded_queries = [
        item["query_id"]
        for item in all_metrics
        if item["evaluation_status"] != "included"
    ]

    summary = {
        "retriever": retriever,
        "k": K,
        "relevant_threshold": RELEVANT_THRESHOLD,
        "relevance_scale": "0-5",
        "num_queries_available": len(all_metrics),
        "num_queries_evaluated": len(evaluated_metrics),
        "excluded_queries": excluded_queries,
        f"missing_{retriever}_results": missing_results,
        "mean_ndcg_at_10": round(mean_ndcg_at_10, 4),
        "mean_precision_at_10": round(mean_precision_at_10, 4),
        "mean_recall_at_10": round(mean_recall_at_10, 4),
        "mean_mrr_at_10": round(mean_mrr_at_10, 4),
        "per_query": [
            {
                **item,
                "precision_at_10": (
                    round(item["precision_at_10"], 4)
                    if item["precision_at_10"] is not None
                    else None
                ),
                "recall_at_10": (
                    round(item["recall_at_10"], 4)
                    if item["recall_at_10"] is not None
                    else None
                ),
                "mrr_at_10": (
                    round(item["mrr_at_10"], 4)
                    if item["mrr_at_10"] is not None
                    else None
                ),
                "dcg_at_10": (
                    round(item["dcg_at_10"], 4)
                    if item["dcg_at_10"] is not None
                    else None
                ),
                "idcg_at_10": (
                    round(item["idcg_at_10"], 4)
                    if item["idcg_at_10"] is not None
                    else None
                ),
                "ndcg_at_10": (
                    round(item["ndcg_at_10"], 4)
                    if item["ndcg_at_10"] is not None
                    else None
                ),
            }
            for item in all_metrics
        ],
    }

    metrics_file.parent.mkdir(parents=True, exist_ok=True)

    with metrics_file.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("\nOverall results:")
    print(f"Queries evaluated: {len(evaluated_metrics)}")
    print(f"Queries excluded: {len(excluded_queries)}")
    print(f"Mean nDCG@10:      {mean_ndcg_at_10:.4f}")
    print(f"Mean Precision@10: {mean_precision_at_10:.4f}")
    print(f"Mean Recall@10:    {mean_recall_at_10:.4f}")
    print(f"Mean MRR@10:       {mean_mrr_at_10:.4f}")
    print(f"Saved to: {metrics_file.relative_to(ROOT)}")


if __name__ == "__main__":
    main()