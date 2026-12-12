# scripts/generate_bm25_results.py

import json
from pathlib import Path

from bm25_search import load_documents, search


ROOT = Path(__file__).resolve().parents[1]

EVALUATION_DIR = ROOT / "data" / "evaluation"
TEST_QUERIES_FILE = EVALUATION_DIR / "test_queries.json"
RESULTS_DIR = ROOT / "results" / "bm25"


def main():
    if not TEST_QUERIES_FILE.exists():
        raise FileNotFoundError(
            f"Testfragen nicht gefunden: {TEST_QUERIES_FILE}"
        )

    with TEST_QUERIES_FILE.open("r", encoding="utf-8") as file:
        evaluation_data = json.load(file)

    test_queries = evaluation_data.get("test_queries", [])

    if not test_queries:
        raise ValueError(
            "In test_queries.json wurden keine Testfragen gefunden."
        )

    documents = load_documents()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"Starte BM25-Suche für {len(test_queries)} Testfragen.\n"
    )

    for test_query in test_queries:
        query_id = test_query["query_id"]
        query = test_query["information_need"]

        print(f"[{query_id}] {query}")
        results = search(query, documents, top_k=20)

        output = {
            "query_id": query_id,
            "query": query,
            "information_need": test_query.get("information_need"),
            "retriever": "bm25",
            "top_k": 20,
            "results": results,
        }

        output_filename = f"bm25_{query_id.lower()}_top20.json"
        output_path = RESULTS_DIR / output_filename

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(output, file, ensure_ascii=False, indent=2)

        print(f"  Gespeichert: {output_path.relative_to(ROOT)}\n")

    print("BM25-Suche abgeschlossen.")


if __name__ == "__main__":
    main()