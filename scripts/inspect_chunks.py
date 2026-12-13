import argparse

from chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    MODEL_ID,
    chunk_documents,
    encode_full_text,
    validate_chunk_settings,
)
from search_data import load_documents


def main():
    parser = argparse.ArgumentParser(
        description="Displays the chunks of a document for inspection, including tokenization and truncation details."
    )
    parser.add_argument("document_id", help="Answer or Fact ID, e.g., p02_q3")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Chunk size in model tokens; 0 shows the unchunked text.",
    )
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    args = parser.parse_args()

    try:
        validate_chunk_settings(args.chunk_size, args.overlap)
    except ValueError as error:
        parser.error(str(error))

    documents = load_documents()
    document = next(
        (item for item in documents if item["document_id"] == args.document_id),
        None,
    )
    if document is None:
        parser.error(f"Document not found: {args.document_id}")

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_ID)
    tokenizer = model.tokenizer
    chunks = chunk_documents(
        [document],
        tokenizer,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    print(f"Modell: {MODEL_ID} (max. {model.max_seq_length} Tokens inc. Special Tokens)")
    print(f"Dokument: {args.document_id} | Chunkgröße: {args.chunk_size}")
    print("\nFull document text:")
    print(document["text"])
    print(f"\nChunks ({len(chunks)}):")

    for index, chunk in enumerate(chunks, start=1):
        chunk_text = chunk["chunk_text"]
        raw_token_ids = encode_full_text(
            tokenizer,
            chunk_text,
            add_special_tokens=False,
        ).ids
        full_input_ids = encode_full_text(
            tokenizer,
            chunk_text,
            add_special_tokens=True,
        ).ids
        model_input_ids = tokenizer(
            chunk_text,
            add_special_tokens=True,
            truncation=True,
            max_length=model.max_seq_length,
        )["input_ids"]
        embedded_text = tokenizer.decode(
            model_input_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        was_truncated = len(full_input_ids) > model.max_seq_length

        print(
            f"\n--- Chunk {index}/{len(chunks)} "
            f"({len(raw_token_ids)} Tokens; "
            f"{len(model_input_ids)}/{model.max_seq_length} Model Tokens) ---"
        )
        print(f"Shortened: {'yes' if was_truncated else 'no'}")
        print(embedded_text)


if __name__ == "__main__":
    main()
