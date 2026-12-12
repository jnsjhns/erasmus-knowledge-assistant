import argparse
import json

from chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    default_run_id,
    validate_chunk_settings,
    validate_run_id,
)
from search_data import ROOT, load_documents, load_test_queries
from semantic_search import MODEL_ID, build_index, search


TOP_K = 20
RETRIEVER = "semantic"


def main():
    parser = argparse.ArgumentParser(
        description="Generate semantic results for all evaluation questions."
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument(
        "--run-id",
        help="Optional run label; by default the chunk settings are used.",
    )
    args = parser.parse_args()

    try:
        validate_chunk_settings(args.chunk_size, args.overlap)
        run_id = args.run_id or default_run_id(args.chunk_size, args.overlap)
        validate_run_id(run_id)
    except ValueError as error:
        parser.error(str(error))

    results_dir = ROOT / "results" / run_id / RETRIEVER
    test_queries = load_test_queries()
    documents = load_documents()
    model, chunks, document_embeddings = build_index(
        documents,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"Starte semantische Suche für {len(test_queries)} Testfragen.\n")

    for test_query in test_queries:
        query_id = test_query["query_id"]
        query = test_query["information_need"]
        results = search(
            query,
            chunks,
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
            "run_id": run_id,
            "chunk_size_tokens": args.chunk_size,
            "overlap_tokens": args.overlap,
            "top_k": TOP_K,
            "results": results,
        }
        output_path = (
            results_dir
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
