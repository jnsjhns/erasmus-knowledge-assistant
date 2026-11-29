import argparse
import json
from pathlib import Path

from bm25_search import load_documents
from semantic_search import (
    CHUNKING_FIXED,
    CHUNKING_SENTENCE,
    CHUNK_OVERLAP_TOKENS,
    CHUNK_SIZE_TOKENS,
    MODEL_NAME,
    SENTENCE_OVERLAP_COUNT,
    SentenceTransformer,
    build_or_load_embeddings,
    chunk_documents,
    load_question_texts,
    search,
)


ROOT = Path(__file__).resolve().parents[1]
TEST_QUERIES_FILE = ROOT / "data" / "evaluation" / "test_queries.json"
TOP_K = 20


def main():
    parser = argparse.ArgumentParser(
        description="Generate semantic results for all evaluation queries."
    )
    parser.add_argument(
        "--include-question-context",
        action="store_true",
        help="Include each interview question in its document embeddings.",
    )
    parser.add_argument(
        "--sentence-boundaries",
        action="store_true",
        help="Create chunks at sentence boundaries without question context.",
    )
    parser.add_argument(
        "--query-field",
        choices=("query", "information_need"),
        default="query",
        help="Which test-query field to use as the search text.",
    )
    args = parser.parse_args()

    if args.sentence_boundaries and args.include_question_context:
        parser.error(
            "--sentence-boundaries cannot be combined with "
            "--include-question-context."
        )

    if not TEST_QUERIES_FILE.exists():
        raise FileNotFoundError(f"Testfragen nicht gefunden: {TEST_QUERIES_FILE}")

    evaluation_data = json.loads(TEST_QUERIES_FILE.read_text(encoding="utf-8"))
    test_queries = evaluation_data.get("test_queries", [])
    if not test_queries:
        raise ValueError("In test_queries.json wurden keine Testfragen gefunden.")
    for test_query in test_queries:
        query_text = test_query.get(args.query_field)
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError(
                f"Testfrage {test_query.get('query_id', '<unknown>')} "
                f"hat kein gültiges Feld '{args.query_field}'."
            )

    chunking_strategy = (
        CHUNKING_SENTENCE if args.sentence_boundaries else CHUNKING_FIXED
    )
    documents = load_documents()
    model = SentenceTransformer(MODEL_NAME)
    question_texts = (
        load_question_texts()
        if args.include_question_context
        else None
    )
    document_chunks = chunk_documents(
        documents,
        model.tokenizer,
        model.max_seq_length,
        include_question_context=args.include_question_context,
        question_texts=question_texts,
        chunking_strategy=chunking_strategy,
    )
    document_embeddings = build_or_load_embeddings(
        document_chunks,
        model,
        chunking_strategy=chunking_strategy,
    )
    if args.sentence_boundaries:
        retriever = "semantic_sentence_chunked"
    elif args.include_question_context:
        retriever = "semantic_question_chunked"
    else:
        retriever = "semantic_chunked"
    if args.query_field != "query":
        retriever = f"{retriever}_{args.query_field}"
    results_dir = ROOT / "results" / retriever
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"Starte semantische Suche für {len(test_queries)} Testfragen.\n")

    for test_query in test_queries:
        query_id = test_query["query_id"]
        query = test_query[args.query_field]
        results = search(
            query,
            document_chunks,
            model,
            top_k=TOP_K,
            document_embeddings=document_embeddings,
        )

        output = {
            "query_id": query_id,
            "query": query,
            "query_field": args.query_field,
            "keyword_query": test_query.get("query"),
            "information_need": test_query.get("information_need"),
            "retriever": retriever,
            "model": MODEL_NAME,
            "chunking_strategy": chunking_strategy,
            "chunk_size_tokens": CHUNK_SIZE_TOKENS,
            "chunk_overlap_tokens": (
                CHUNK_OVERLAP_TOKENS
                if not args.sentence_boundaries
                else None
            ),
            "sentence_overlap_count": (
                SENTENCE_OVERLAP_COUNT
                if args.sentence_boundaries
                else None
            ),
            "include_question_context": args.include_question_context,
            "top_k": TOP_K,
            "results": results,
        }
        output_path = (
            results_dir / f"{retriever}_{query_id.lower()}_top{TOP_K}.json"
        )
        output_path.write_text(
            json.dumps(output, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[{query_id}] {query}")
        print(f"  Gespeichert: {output_path.relative_to(ROOT)}\n")

    print(f"Semantische Suche ({retriever}) abgeschlossen.")


if __name__ == "__main__":
    main()
