import re


MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CHUNK_SIZE = 100
DEFAULT_OVERLAP = 20


def default_run_id(chunk_size, overlap):
    return f"chunk{chunk_size}_overlap{overlap}"


def validate_chunk_settings(chunk_size, overlap):
    if chunk_size < 0:
        raise ValueError("chunk_size darf nicht negativ sein.")
    if overlap < 0:
        raise ValueError("overlap darf nicht negativ sein.")
    if chunk_size == 0 and overlap != 0:
        raise ValueError("Bei deaktiviertem Chunking muss overlap 0 sein.")
    if chunk_size > 0 and overlap >= chunk_size:
        raise ValueError("overlap muss kleiner als chunk_size sein.")


def validate_run_id(run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
        raise ValueError("run_id darf nur Buchstaben, Zahlen, '.', '_' und '-' enthalten.")


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)


def encode_full_text(tokenizer, text, add_special_tokens=False):
    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
    if backend_tokenizer is None:
        return None

    tokenizer_type = type(backend_tokenizer)
    full_tokenizer = tokenizer_type.from_str(backend_tokenizer.to_str())
    full_tokenizer.no_truncation()
    return full_tokenizer.encode(text, add_special_tokens=add_special_tokens)


def chunk_documents(
    documents,
    tokenizer,
    chunk_size=DEFAULT_CHUNK_SIZE,
    overlap=DEFAULT_OVERLAP,
):
    validate_chunk_settings(chunk_size, overlap)

    chunks = []
    for document in documents:
        text = document["text"]
        if chunk_size == 0:
            offsets = [(0, len(text))]
        elif tokenizer is None:
            raise ValueError("Ein Tokenizer ist erforderlich, wenn Chunking aktiviert ist.")
        else:
            encoding = encode_full_text(tokenizer, text)
            if encoding is None:
                encoded = tokenizer(
                    text,
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                )
                offsets = encoded["offset_mapping"]
            else:
                offsets = encoding.offsets
            offsets = [
                (start, end)
                for start, end in offsets
                if end > start
            ]

        if not offsets:
            offsets = [(0, len(text))]

        start_token = 0
        chunk_index = 0
        while start_token < len(offsets):
            end_token = (
                len(offsets)
                if chunk_size == 0
                else min(start_token + chunk_size, len(offsets))
            )
            start_char = offsets[start_token][0]
            end_char = offsets[end_token - 1][1]

            chunks.append({
                **document,
                "chunk_id": f"{document['document_id']}_{chunk_index}",
                "chunk_index": chunk_index,
                "chunk_text": text[start_char:end_char],
            })
            chunk_index += 1

            if end_token == len(offsets) or chunk_size == 0:
                break
            start_token += chunk_size - overlap

    return chunks


def aggregate_chunk_scores(chunk_scores, top_k):
    best_chunk_by_document = {}
    for chunk, score in chunk_scores:
        document_id = chunk["document_id"]
        current = best_chunk_by_document.get(document_id)
        if current is None or score > current[1]:
            best_chunk_by_document[document_id] = (chunk, float(score))

    ranked = sorted(
        best_chunk_by_document.values(),
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]

    return [
        {
            "rank": rank,
            "score": round(score, 4),
            "document_id": chunk["document_id"],
            "source_type": chunk["source_type"],
            "topic": chunk.get("topic", ""),
            "text": chunk["text"],
            "matched_chunk": chunk["chunk_text"],
            "chunk_id": chunk["chunk_id"],
        }
        for rank, (chunk, score) in enumerate(ranked, start=1)
    ]
