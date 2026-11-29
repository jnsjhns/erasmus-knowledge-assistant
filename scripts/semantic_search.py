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
QUESTIONS_FILE = ROOT / "data" / "processed" / "questions.json"
CHUNK_SIZE_TOKENS = 100
CHUNK_OVERLAP_TOKENS = 20


def load_question_texts():
    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(f"Interviewfragen nicht gefunden: {QUESTIONS_FILE}")

    question_data = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    questions = question_data.get("interview_guide", {}).get("questions", [])
    if not questions:
        raise ValueError(f"Keine Interviewfragen gefunden: {QUESTIONS_FILE}")

    return {
        question["question_id"]: question["text"]
        for question in questions
    }


def chunk_documents(
    documents,
    tokenizer,
    max_seq_length,
    include_question_context=False,
    question_texts=None,
):
    if CHUNK_SIZE_TOKENS <= CHUNK_OVERLAP_TOKENS:
        raise ValueError("Chunkgröße muss größer als der Überlapp sein.")

    chunked_documents = []

    for document in documents:
        question_context = None
        if include_question_context and document["source_type"] == "interview":
            question_context = document.get("question_text")
            if not question_context:
                question_id = (
                    document.get("question_id")
                    or document.get("parent_question_id")
                )
                question_context = (question_texts or {}).get(question_id)

            if not question_context:
                raise ValueError(
                    "Keine passende Interviewfrage für Dokument gefunden: "
                    f"{document['document_id']}"
                )

        prefix = (
            f"Frage: {question_context}\nAntwort: "
            if question_context
            else ""
        )
        prefix_tokens = len(
            tokenizer.encode(prefix, add_special_tokens=False, verbose=False)
        )
        special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
        chunk_size = min(
            CHUNK_SIZE_TOKENS,
            max_seq_length - prefix_tokens - special_tokens - 4,
        )
        if chunk_size <= CHUNK_OVERLAP_TOKENS:
            raise ValueError(
                "Die Frage lässt zu wenig Platz für einen Antwort-Chunk: "
                f"{document['document_id']}"
            )
        chunk_step = chunk_size - CHUNK_OVERLAP_TOKENS

        token_ids = tokenizer.encode(
            document["text"],
            add_special_tokens=False,
            verbose=False,
        )
        if not token_ids:
            raise ValueError(
                f"Dokument ohne Tokens gefunden: {document['document_id']}"
            )

        for chunk_index, start in enumerate(range(0, len(token_ids), chunk_step)):
            chunk_text = tokenizer.decode(
                token_ids[start:start + chunk_size],
                skip_special_tokens=True,
            )
            embedding_text = f"{prefix}{chunk_text}"
            encoded_length = len(
                tokenizer.encode(
                    embedding_text,
                    add_special_tokens=True,
                    verbose=False,
                )
            )
            if encoded_length > max_seq_length:
                raise ValueError(
                    "Frage und Antwort-Chunk überschreiten das Modelllimit "
                    f"({encoded_length} > {max_seq_length} Tokens): "
                    f"{document['document_id']}"
                )

            chunk = dict(document)
            chunk["chunk_id"] = f"{document['document_id']}__chunk_{chunk_index}"
            chunk["original_text"] = document["text"]
            chunk["text"] = embedding_text
            chunk["matched_text"] = chunk_text
            chunk["question_context"] = question_context
            chunked_documents.append(chunk)

            if start + chunk_size >= len(token_ids):
                break

    return chunked_documents


def build_or_load_embeddings(document_chunks, model):
    chunk_ids = [chunk["chunk_id"] for chunk in document_chunks]
    fingerprint_data = [
        {
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "text": chunk["text"],
            "question_context": chunk["question_context"],
        }
        for chunk in document_chunks
    ]
    fingerprint = hashlib.sha256(
        json.dumps(
            fingerprint_data,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    question_context_enabled = any(
        chunk["question_context"] for chunk in document_chunks
    )

    if EMBEDDINGS_FILE.exists():
        with np.load(EMBEDDINGS_FILE, allow_pickle=False) as cache:
            metadata = json.loads(str(cache["metadata"].item()))
            embeddings = cache["embeddings"]

        if (
            metadata.get("model_name") == MODEL_NAME
            and metadata.get("chunk_ids") == chunk_ids
            and metadata.get("document_fingerprint") == fingerprint
            and metadata.get("max_seq_length") == model.max_seq_length
            and metadata.get("chunk_size_tokens") == CHUNK_SIZE_TOKENS
            and metadata.get("chunk_overlap_tokens") == CHUNK_OVERLAP_TOKENS
            and metadata.get("question_context_enabled")
            == question_context_enabled
            and embeddings.ndim == 2
            and embeddings.shape[0] == len(document_chunks)
        ):
            return embeddings

    embeddings = model.encode(
        [chunk["text"] for chunk in document_chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    EMBEDDINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_name": MODEL_NAME,
        "chunk_ids": chunk_ids,
        "document_fingerprint": fingerprint,
        "max_seq_length": model.max_seq_length,
        "chunk_size_tokens": CHUNK_SIZE_TOKENS,
        "chunk_overlap_tokens": CHUNK_OVERLAP_TOKENS,
        "question_context_enabled": question_context_enabled,
    }
    np.savez_compressed(
        EMBEDDINGS_FILE,
        embeddings=embeddings,
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    return embeddings


def search(query, document_chunks, model, top_k=20, document_embeddings=None):
    if not query.strip():
        raise ValueError("Die Suchanfrage darf nicht leer sein.")

    if top_k < 1:
        raise ValueError("top_k muss mindestens 1 sein.")

    if not document_chunks:
        return []

    if document_embeddings is None:
        document_embeddings = build_or_load_embeddings(document_chunks, model)

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    scores = document_embeddings @ query_embedding[0]

    best_chunk_per_document = {}
    for score, chunk in zip(scores, document_chunks):
        document_id = chunk["document_id"]
        current = best_chunk_per_document.get(document_id)
        if current is None or score > current["score"]:
            best_chunk_per_document[document_id] = {
                "score": float(score),
                "chunk": chunk,
            }

    ranked = sorted(
        best_chunk_per_document.values(),
        key=lambda item: item["score"],
        reverse=True,
    )[:top_k]

    return [
        {
            "rank": rank,
            "score": round(item["score"], 4),
            "base_score": round(item["score"], 4),
            "document_id": item["chunk"]["document_id"],
            "source_type": item["chunk"]["source_type"],
            "topic": item["chunk"].get("topic", ""),
            "text": item["chunk"]["original_text"],
            "matched_text": item["chunk"]["matched_text"],
        }
        for rank, item in enumerate(ranked, start=1)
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
        "--include-question-context",
        action="store_true",
        help="Die zugehörige Interviewfrage in die Dokument-Embeddings aufnehmen",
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
    )
    document_embeddings = build_or_load_embeddings(document_chunks, model)
    results = search(
        args.query,
        document_chunks,
        model,
        top_k=args.top_k,
        document_embeddings=document_embeddings,
    )

    if args.json or args.output:
        result = {
            "query": args.query,
            "top_k": args.top_k,
            "model": MODEL_NAME,
            "chunk_size_tokens": CHUNK_SIZE_TOKENS,
            "chunk_overlap_tokens": CHUNK_OVERLAP_TOKENS,
            "include_question_context": args.include_question_context,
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
