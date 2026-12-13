# scripts/generate_bm25_results.py

import argparse
import json

from bm25_search import build_index, search_index
from chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    default_run_id,
    load_tokenizer,
    validate_chunk_settings,
    validate_run_id,
)
from search_data import ROOT, load_documents, load_test_queries


def main():
    parser = argparse.ArgumentParser(
        description="Generate BM25 results for all evaluation questions."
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

    results_dir = ROOT / "results" / run_id / "bm25"
    test_queries = load_test_queries()
    documents = load_documents()
    tokenizer = load_tokenizer() if args.chunk_size > 0 else None
    chunks, bm25 = build_index(
        documents,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        tokenizer=tokenizer,
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Starte BM25-Suche für {len(test_queries)} Testfragen.\n"
    )

    for test_query in test_queries:
        query_id = test_query["query_id"]
        query = test_query["information_need"]

        print(f"[{query_id}] {query}")
        results = search_index(
            query,
            chunks,
            bm25,
            top_k=20,
        )

        output = {
            "query_id": query_id,
            "query": query,
            "information_need": test_query.get("information_need"),
            "retriever": "bm25",
            "run_id": run_id,
            "chunk_size_tokens": args.chunk_size,
            "overlap_tokens": args.overlap,
            "top_k": 20,
            "results": results,
        }

        output_filename = f"bm25_{query_id.lower()}_top20.json"
        output_path = results_dir / output_filename

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(output, file, ensure_ascii=False, indent=2)

        print(f"  Gespeichert: {output_path.relative_to(ROOT)}\n")

    print("BM25-Suche abgeschlossen.")


if __name__ == "__main__":
    main()