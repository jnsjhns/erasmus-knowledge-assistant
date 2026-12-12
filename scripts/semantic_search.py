import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from search_data import load_documents


MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def build_index(documents):
    model = SentenceTransformer(MODEL_ID)
    embeddings = model.encode(
        [document["text"] for document in documents],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return model, embeddings


def search(query, documents, model, document_embeddings, top_k=20):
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
    top_indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "rank": rank,
            "score": round(float(scores[index]), 4),
            "document_id": documents[index]["document_id"],
            "source_type": documents[index]["source_type"],
            "topic": documents[index].get("topic", ""),
            "text": documents[index]["text"],
        }
        for rank, index in enumerate(top_indices, start=1)
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Semantische Suche über ISEP-Interviews und offizielle Fakten"
    )
    parser.add_argument("query", help="Suchfrage")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k muss mindestens 1 sein.")

    documents = load_documents()
    model, document_embeddings = build_index(documents)
    results = search(
        args.query,
        documents,
        model,
        document_embeddings,
        top_k=args.top_k,
    )

    if args.json or args.output:
        output = {
            "query": args.query,
            "top_k": args.top_k,
            "model": MODEL_ID,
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
