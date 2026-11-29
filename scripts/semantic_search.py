import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pysbd
from sentence_transformers import SentenceTransformer

from bm25_search import load_documents


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDINGS_FILE = ROOT / "data" / "processed" / "document_embeddings.npz"
QUESTIONS_FILE = ROOT / "data" / "processed" / "questions.json"
CHUNK_SIZE_TOKENS = 100
CHUNK_OVERLAP_TOKENS = 20
SENTENCE_OVERLAP_COUNT = 1
SENTENCE_LANGUAGE = "de"
CHUNKING_FIXED = "fixed"
CHUNKING_SENTENCE = "sentence"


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


def split_sentences(text):
    segmenter = pysbd.Segmenter(
        language=SENTENCE_LANGUAGE,
        clean=False,
    )
    paragraphs = re.split(r"\n\s*\n", text.strip())
    return [
        sentence.strip()
        for paragraph in paragraphs
        if paragraph.strip()
        for sentence in segmenter.segment(re.sub(r"\s+", " ", paragraph))
        if sentence.strip()
    ]


def build_sentence_chunks(text, tokenizer, max_content_tokens):
    sentences = split_sentences(text)
    if not sentences:
        raise ValueError("Dokument enthält keine erkennbaren Sätze.")

    sentence_groups = []
    current_sentences = []
    current_token_count = 0

    def flush_current():
        nonlocal current_sentences, current_token_count
        if current_sentences:
            sentence_groups.append({
                "sentences": current_sentences,
                "token_count": current_token_count,
            })
            current_sentences = []
            current_token_count = 0

    for sentence in sentences:
        sentence_tokens = tokenizer.encode(
            sentence,
            add_special_tokens=False,
            verbose=False,
        )
        if not sentence_tokens:
            continue

        if len(sentence_tokens) > max_content_tokens:
            flush_current()
            overlap_tokens = min(
                CHUNK_OVERLAP_TOKENS,
                max_content_tokens - 1,
            )
            step = max_content_tokens - overlap_tokens
            for start in range(0, len(sentence_tokens), step):
                window = sentence_tokens[start:start + max_content_tokens]
                sentence_groups.append({
                    "text": tokenizer.decode(
                        window,
                        skip_special_tokens=True,
                    ),
                    "token_count": len(window),
                })
                if start + max_content_tokens >= len(sentence_tokens):
                    break
            continue

        if (
            current_sentences
            and current_token_count + len(sentence_tokens) > CHUNK_SIZE_TOKENS
        ):
            flush_current()

        current_sentences.append(sentence)
        current_token_count += len(sentence_tokens)

    flush_current()

    chunks = []
    previous_last_sentence = None
    previous_last_sentence_tokens = 0
    previous_was_sentence_group = False

    for group in sentence_groups:
        if "sentences" not in group:
            chunks.append(group["text"])
            previous_was_sentence_group = False
            continue

        group_sentences = group["sentences"]
        group_text = " ".join(group_sentences)
        group_token_count = group["token_count"]

        if (
            SENTENCE_OVERLAP_COUNT > 0
            and previous_was_sentence_group
            and previous_last_sentence_tokens + group_token_count
            <= max_content_tokens
        ):
            group_text = f"{previous_last_sentence} {group_text}"

        chunks.append(group_text)
        previous_last_sentence = group_sentences[-1]
        previous_last_sentence_tokens = len(
            tokenizer.encode(
                previous_last_sentence,
                add_special_tokens=False,
                verbose=False,
            )
        )
        previous_was_sentence_group = True

    return chunks


def chunk_documents(
    documents,
    tokenizer,
    max_seq_length,
    include_question_context=False,
    question_texts=None,
    chunking_strategy=CHUNKING_FIXED,
):
    if chunking_strategy not in {CHUNKING_FIXED, CHUNKING_SENTENCE}:
        raise ValueError(f"Unbekannte Chunking-Strategie: {chunking_strategy}")
    if chunking_strategy == CHUNKING_SENTENCE and include_question_context:
        raise ValueError(
            "Satzbasiertes Chunking wird ohne Fragekontext ausgeführt."
        )

    if CHUNK_SIZE_TOKENS <= CHUNK_OVERLAP_TOKENS:
        raise ValueError("Chunkgröße muss größer als der Überlapp sein.")

    chunked_documents = []
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)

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
        max_content_tokens = (
            max_seq_length - prefix_tokens - special_tokens - 4
        )
        if max_content_tokens <= CHUNK_OVERLAP_TOKENS:
            raise ValueError(
                "Zu wenig Platz für einen Dokument-Chunk: "
                f"{document['document_id']}"
            )

        if chunking_strategy == CHUNKING_SENTENCE:
            chunk_texts = build_sentence_chunks(
                document["text"],
                tokenizer,
                max_content_tokens,
            )
        else:
            chunk_size = min(CHUNK_SIZE_TOKENS, max_content_tokens)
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

            chunk_texts = []
            for start in range(0, len(token_ids), chunk_step):
                chunk_texts.append(
                    tokenizer.decode(
                        token_ids[start:start + chunk_size],
                        skip_special_tokens=True,
                    )
                )
                if start + chunk_size >= len(token_ids):
                    break

        for chunk_index, chunk_text in enumerate(chunk_texts):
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
                    "Der Dokument-Chunk überschreitet das Modelllimit "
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

    return chunked_documents


def build_or_load_embeddings(
    document_chunks,
    model,
    chunking_strategy=CHUNKING_FIXED,
):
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
            and metadata.get("chunking_strategy", CHUNKING_FIXED)
            == chunking_strategy
            and metadata.get(
                "sentence_overlap_count",
                SENTENCE_OVERLAP_COUNT,
            ) == SENTENCE_OVERLAP_COUNT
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
        "chunking_strategy": chunking_strategy,
        "sentence_overlap_count": SENTENCE_OVERLAP_COUNT,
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
        "--sentence-boundaries",
        action="store_true",
        help="Sätze statt fester Token-Fenster als Chunk-Grenzen verwenden",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Pfad zur JSON-Ausgabedatei",
    )

    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k muss mindestens 1 sein.")
    if args.sentence_boundaries and args.include_question_context:
        parser.error(
            "--sentence-boundaries kann nicht mit "
            "--include-question-context kombiniert werden."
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
            "chunking_strategy": chunking_strategy,
            "chunk_size_tokens": CHUNK_SIZE_TOKENS,
            "chunk_overlap_tokens": (
                CHUNK_OVERLAP_TOKENS
                if chunking_strategy == CHUNKING_FIXED
                else None
            ),
            "sentence_overlap_count": (
                SENTENCE_OVERLAP_COUNT
                if chunking_strategy == CHUNKING_SENTENCE
                else None
            ),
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
