import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    MODEL_ID,
    aggregate_chunk_scores,
    chunk_documents,
    validate_chunk_settings,
)
from search_data import load_documents


def build_index(documents, chunk_size=DEFAULT_CHUNK_SIZE, overlap=DEFAULT_OVERLAP):
    model = SentenceTransformer(MODEL_ID)
    chunks = chunk_documents(
        documents,
        model.tokenizer,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    embeddings = model.encode(
        [chunk["chunk_text"] for chunk in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return model, chunks, embeddings


def search(query, chunks, model, document_embeddings, top_k=20):
    if not query.strip():
        raise ValueError("Die Suchanfrage darf nicht leer sein.")
    if top_k < 1:
        raise ValueError("top_k muss mindestens 1 sein.")

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]
    scores = document_embeddings @ query_embedding
    return aggregate_chunk_scores(zip(chunks, scores), top_k)


def main():
    parser = argparse.ArgumentParser(
        description="Semantische Suche über ISEP-Interviews und offizielle Fakten"
    )
    parser.add_argument("query", help="Suchfrage")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k muss mindestens 1 sein.")
    try:
        validate_chunk_settings(args.chunk_size, args.overlap)
    except ValueError as error:
        parser.error(str(error))

    documents = load_documents()
    model, chunks, document_embeddings = build_index(
        documents,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    results = search(
        args.query,
        chunks,
        model,
        document_embeddings,
        top_k=args.top_k,
    )

    if args.json or args.output:
        output = {
            "query": args.query,
            "top_k": args.top_k,
            "model": MODEL_ID,
            "chunk_size_tokens": args.chunk_size,
            "overlap_tokens": args.overlap,
            "results": results,
        }
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(output, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"Ergebnis gespeichert: {args.output}")
        else:
            print(json.dumps(output, ensure_ascii=False, indent=2))
        return

    for result in results:
        print(
            f"{result['rank']}. {result['score']:.4f} "
            f"{result['document_id']} ({result['source_type']})"
        )
        print(f"{result['text'][:300]}...\n")


if __name__ == "__main__":
    main()
