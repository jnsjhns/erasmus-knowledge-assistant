import argparse
import json
import re
from pathlib import Path

from nltk.corpus import stopwords
from rank_bm25 import BM25Okapi

from chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    aggregate_chunk_scores,
    chunk_documents,
    load_tokenizer,
    validate_chunk_settings,
)
from search_data import load_documents

STOPWORDS = set(stopwords.words("german"))


def tokenize(text):
    return [
        token
        for token in re.findall(r"[a-zäöüß0-9]+", text.lower())
        if token not in STOPWORDS
    ]


def build_index(
    documents,
    chunk_size=DEFAULT_CHUNK_SIZE,
    overlap=DEFAULT_OVERLAP,
    tokenizer=None,
):
    validate_chunk_settings(chunk_size, overlap)

    if tokenizer is None and chunk_size > 0:
        tokenizer = load_tokenizer()

    chunks = chunk_documents(
        documents,
        tokenizer,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    tokenized_corpus = [
        tokenize(chunk["chunk_text"])
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)
    return chunks, bm25


def search_index(query, chunks, bm25, top_k=20):
    if top_k < 1:
        raise ValueError("top_k muss mindestens 1 sein.")

    tokenized_query = tokenize(query)

    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)

    chunk_scores = [
        (chunk, float(score))
        for chunk, score in zip(chunks, scores)
        if score > 0
    ]
    return aggregate_chunk_scores(chunk_scores, top_k)


def search(
    query,
    documents,
    top_k=20,
    chunk_size=DEFAULT_CHUNK_SIZE,
    overlap=DEFAULT_OVERLAP,
    tokenizer=None,
):
    chunks, bm25 = build_index(
        documents,
        chunk_size=chunk_size,
        overlap=overlap,
        tokenizer=tokenizer,
    )
    return search_index(query, chunks, bm25, top_k=top_k)


def print_human_results(query, results):
    print(f"\nSuche: {query}\n")
    print(f"Top {len(results)} Treffer:\n")

    if not results:
        print("Keine Treffer gefunden.")
        return

    for result in results:
        document = result
        print(f"{result['rank']}. Score: {result['score']:.2f}")
        print(f"Quelle: {result['source_type']}")

        if result["source_type"] == "interview":
            print(f"Interview: {result['document_id']}")
        else:
            print(f"Fakt: {result['document_id']} | Thema: {result['topic']}")

        print(result["text"][:300] + "...\n")


def main():
    parser = argparse.ArgumentParser(
        description="BM25-Suche über ISEP-Interviews und offizielle Fakten"
    )

    parser.add_argument("query", help="Suchanfrage")
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Anzahl der zurückgegebenen Treffer"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Chunkgröße in Modell-Tokens; 0 deaktiviert Chunking.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help="Überlappung in Modell-Tokens.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Ergebnis als JSON ausgeben"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Pfad zur JSON-Ausgabedatei"
    )

    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k muss mindestens 1 sein.")
    try:
        validate_chunk_settings(args.chunk_size, args.overlap)
    except ValueError as error:
        parser.error(str(error))

    documents = load_documents()
    results = search(
        args.query,
        documents,
        top_k=args.top_k,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    if args.json or args.output:
        result = {
            "query": args.query,
            "top_k": args.top_k,
            "chunk_size_tokens": args.chunk_size,
            "overlap_tokens": args.overlap,
            "results": results
        }

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)

            args.output.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )

            print(f"Ergebnis gespeichert: {args.output}")
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_human_results(args.query, results)


if __name__ == "__main__":
    main()