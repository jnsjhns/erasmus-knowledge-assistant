# scripts/generate_bm25_results.py

import json

from bm25_search import search
from search_data import ROOT, load_documents, load_test_queries


RESULTS_DIR = ROOT / "results" / "bm25"


def main():
    test_queries = load_test_queries()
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