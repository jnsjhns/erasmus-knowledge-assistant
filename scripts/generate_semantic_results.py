import json

from search_data import ROOT, load_documents, load_test_queries
from semantic_search import MODEL_ID, build_index, search


RESULTS_DIR = ROOT / "results" / "semantic"
TOP_K = 20
RETRIEVER = "semantic"


def main():
    test_queries = load_test_queries()
    documents = load_documents()
    model, document_embeddings = build_index(documents)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Starte semantische Suche für {len(test_queries)} Testfragen.\n")

    for test_query in test_queries:
        query_id = test_query["query_id"]
        query = test_query["information_need"]
        results = search(
            query,
            documents,
            model,
            document_embeddings,
            top_k=TOP_K,
        )

        output = {
            "query_id": query_id,
            "query": query,
            "information_need": test_query.get("information_need"),
            "retriever": RETRIEVER,
            "model": MODEL_ID,
            "top_k": TOP_K,
            "results": results,
        }
        output_path = (
            RESULTS_DIR
            / f"{RETRIEVER}_{query_id.lower()}_top{TOP_K}.json"
        )
        output_path.write_text(
            json.dumps(output, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[{query_id}] {query}")
        print(f"  Gespeichert: {output_path.relative_to(ROOT)}\n")

    print("Semantische Suche abgeschlossen.")


if __name__ == "__main__":
    main()
