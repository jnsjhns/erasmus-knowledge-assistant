import argparse
import json
import math
from pathlib import Path

from chunking import validate_run_id


ROOT = Path(__file__).resolve().parents[1]

REFERENCE_STANDARD_DIR = ROOT / "data" / "evaluation" / "reference_standard"
RESULTS_DIR = ROOT / "results"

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
    Read retrieved document IDs from the 'results' field.
    Use at most the first K results.
    """
    return [
        result["document_id"]
        for result in search_result.get("results", [])[:K]
    ]


def calculate_metrics(reference_standard: dict, search_result: dict) -> dict:
    """
    Compare a search top-K ranking with a query's Reference Standard.
    Documents not listed in the Reference Standard implicitly receive
    a relevance score of 0.
    """
    judgments = {
        item["document_id"]: item["relevance_score"]
        for item in reference_standard.get("results", [])
    }

    retrieved_document_ids = get_document_ids(search_result)

    retrieved_relevance_scores = [
        judgments.get(document_id, 0)
        for document_id in retrieved_document_ids
    ]

    # For true @10 metrics, treat missing search results as non-relevant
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
            "query_id": reference_standard["query_id"],
            "query": reference_standard["query"],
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
        "query_id": reference_standard["query_id"],
        "query": reference_standard["query"],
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
        description="Evaluate search results against the Reference Standard."
    )
    parser.add_argument(
        "--retriever",
        choices=["bm25", "semantic"],
        default="bm25",
        help="Search results to evaluate (default: bm25).",
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="Run folder under results/<run-id>/.",
    )
    args = parser.parse_args()

    try:
        validate_run_id(args.run_id)
    except ValueError as error:
        parser.error(str(error))
    results_dir = RESULTS_DIR / args.run_id / args.retriever
    metrics_file = RESULTS_DIR / args.run_id / "metrics" / f"{args.retriever}_metrics.json"

    if not REFERENCE_STANDARD_DIR.exists():
        raise FileNotFoundError(
            f"Reference Standard directory not found: {REFERENCE_STANDARD_DIR}"
        )

    if not results_dir.exists():
        raise FileNotFoundError(f"Search results directory not found: {results_dir}")

    reference_files = sorted(REFERENCE_STANDARD_DIR.glob("Q*.json"))

    if not reference_files:
        raise FileNotFoundError(
            f"No Reference Standard files found in {REFERENCE_STANDARD_DIR}."
        )

    all_metrics = []
    missing_results = []

    for reference_file in reference_files:
        reference_standard = load_json(reference_file)
        query_id = reference_standard["query_id"]

        result_file = results_dir / f"{args.retriever}_{query_id.lower()}_top20.json"

        if not result_file.exists():
            print(f"No {args.retriever} result for {query_id}: {result_file.name}")
            missing_results.append(query_id)
            continue

        search_result = load_json(result_file)

        metrics = calculate_metrics(reference_standard, search_result)
        all_metrics.append(metrics)

        if metrics["evaluation_status"] != "included":
            print(
                f"{query_id}: excluded "
                "(no relevant Reference Standard judgments)"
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
            f"No {args.retriever} results could be evaluated against the Reference Standard."
        )

    evaluated_metrics = [
        item for item in all_metrics
        if item["evaluation_status"] == "included"
    ]

    if not evaluated_metrics:
        raise ValueError(
            "No queries have relevant Reference Standard judgments."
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
        "retriever": args.retriever,
        "run_id": args.run_id,
        "k": K,
        "relevant_threshold": RELEVANT_THRESHOLD,
        "relevance_scale": "0-5",
        "num_queries_available": len(all_metrics),
        "num_queries_evaluated": len(evaluated_metrics),
        "excluded_queries": excluded_queries,
        "missing_results": missing_results,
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