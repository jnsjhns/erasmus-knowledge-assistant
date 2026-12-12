import argparse

from chunking import MODEL_ID


def compare_chunks(chunk_a, chunk_b, model):
    if not chunk_a.strip() or not chunk_b.strip():
        raise ValueError("Beide Chunks müssen Text enthalten.")

    embeddings = model.encode(
        [chunk_a, chunk_b],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    similarity = float(embeddings[0] @ embeddings[1])
    return embeddings, similarity


def main():
    parser = argparse.ArgumentParser(
        description="Vergleicht zwei Text-Chunks mit dem Semantic-Search-Modell."
    )
    parser.add_argument("chunk_a", nargs="?", help="Erster Text-Chunk")
    parser.add_argument("chunk_b", nargs="?", help="Zweiter Text-Chunk")
    parser.add_argument(
        "--show-vectors",
        action="store_true",
        help="Gibt zusätzlich beide vollständigen Embedding-Vektoren aus.",
    )
    args = parser.parse_args()

    if (args.chunk_a is None) != (args.chunk_b is None):
        parser.error("Bitte beide Chunks als Argumente angeben oder keines.")

    chunk_a = args.chunk_a
    chunk_b = args.chunk_b
    if chunk_a is None:
        chunk_a = input("Chunk 1: ")
        chunk_b = input("Chunk 2: ")

    if not chunk_a.strip() or not chunk_b.strip():
        parser.error("Beide Chunks müssen Text enthalten.")

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_ID)
    embeddings, similarity = compare_chunks(chunk_a, chunk_b, model)

    print(f"Modell: {MODEL_ID}")
    print(f"Vektordimensionen: {embeddings.shape[1]}")
    print(f"Cosine Similarity: {similarity:.4f}")

    if args.show_vectors:
        print(f"Embedding 1: {embeddings[0].tolist()}")
        print(f"Embedding 2: {embeddings[1].tolist()}")


if __name__ == "__main__":
    main()
