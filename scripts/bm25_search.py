import argparse
import json
import re
from pathlib import Path

from nltk.corpus import stopwords
from rank_bm25 import BM25Okapi

from search_data import load_documents

STOPWORDS = set(stopwords.words("german"))


def tokenize(text):
    return [
        token
        for token in re.findall(r"[a-zäöüß0-9]+", text.lower())
        if token not in STOPWORDS
    ]


def search(query, documents, top_k=20):
    tokenized_corpus = [
        tokenize(document["text"])
        for document in documents
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_query = tokenize(query)

    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)

    ranked = sorted(
        (
            (float(score), document)
            for score, document in zip(scores, documents)
            if score > 0
        ),
        key=lambda item: item[0],
        reverse=True,
    )

    return [
        {
            "rank": rank,
            "score": round(score, 4),
            "document_id": document["document_id"],
            "source_type": document["source_type"],
            "topic": document.get("topic", ""),
            "text": document["text"]
        }
        for rank, (score, document) in enumerate(ranked[:top_k], start=1)
    ]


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

    documents = load_documents()
    results = search(
        args.query,
        documents,
        top_k=args.top_k,
    )

    if args.json or args.output:
        result = {
            "query": args.query,
            "top_k": args.top_k,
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