import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from bm25_search import load_documents


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDINGS_FILE = ROOT / "data" / "processed" / "document_embeddings.npz"


def build_or_load_embeddings(documents, model):
    document_ids = [document["document_id"] for document in documents]
    fingerprint_data = [
        {"document_id": document["document_id"], "text": document["text"]}
        for document in documents
    ]
    fingerprint = hashlib.sha256(
        json.dumps(
            fingerprint_data,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    if EMBEDDINGS_FILE.exists():
        with np.load(EMBEDDINGS_FILE, allow_pickle=False) as cache:
            metadata = json.loads(str(cache["metadata"].item()))
            embeddings = cache["embeddings"]

        if (
            metadata.get("model_name") == MODEL_NAME
            and metadata.get("document_ids") == document_ids
            and metadata.get("document_fingerprint") == fingerprint
            and embeddings.ndim == 2
            and embeddings.shape[0] == len(documents)
        ):
            return embeddings

    embeddings = model.encode(
        [document["text"] for document in documents],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    EMBEDDINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_name": MODEL_NAME,
        "document_ids": document_ids,
        "document_fingerprint": fingerprint,
    }
    np.savez_compressed(
        EMBEDDINGS_FILE,
        embeddings=embeddings,
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    return embeddings


def search(query, documents, model, top_k=20):
    if not query.strip():
        raise ValueError("Die Suchanfrage darf nicht leer sein.")

    if top_k < 1:
        raise ValueError("top_k muss mindestens 1 sein.")

    if not documents:
        return []

    document_embeddings = build_or_load_embeddings(documents, model)
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    scores = document_embeddings @ query_embedding[0]

    ranked = sorted(
        zip(scores, documents),
        key=lambda item: item[0],
        reverse=True,
    )[:top_k]

    return [
        {
            "rank": rank,
            "score": round(float(score), 4),
            "base_score": round(float(score), 4),
            "document_id": document["document_id"],
            "source_type": document["source_type"],
            "topic": document.get("topic", ""),
            "text": document["text"],
        }
        for rank, (score, document) in enumerate(ranked, start=1)
    ]


def print_human_results(query, results):
    print(f"\nSemantische Suche: {query}\n")
    print(f"Top {len(results)} Treffer:\n")

    if not results:
        print("Keine Dokumente gefunden.")
        return

    for result in results:
        print(
            f"{result['rank']}. Cosine-Score: {result['score']:.4f} "
            f"| {result['source_type']} | {result['document_id']}"
        )
        if result["topic"]:
            print(f"Thema: {result['topic']}")
        print(result["text"][:300] + "...\n")


def main():
    parser = argparse.ArgumentParser(
        description="Semantische Suche über ISEP-Interviews und offizielle Fakten"
    )
    parser.add_argument("query", help="Suchanfrage")
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Anzahl der zurückgegebenen Treffer",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Ergebnis als JSON ausgeben",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Pfad zur JSON-Ausgabedatei",
    )

    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k muss mindestens 1 sein.")

    documents = load_documents()
    model = SentenceTransformer(MODEL_NAME)
    results = search(args.query, documents, model, top_k=args.top_k)

    if args.json or args.output:
        result = {
            "query": args.query,
            "top_k": args.top_k,
            "model": MODEL_NAME,
            "results": results,
        }

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"Ergebnis gespeichert: {args.output}")
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_human_results(args.query, results)


if __name__ == "__main__":
    main()
