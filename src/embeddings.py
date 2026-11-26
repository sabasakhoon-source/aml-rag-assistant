
from sentence_transformers import SentenceTransformer


def generate_embeddings(chunks):
    """
    Generate vector embeddings for text chunks.
    """

    # Load the embedding model
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Extract text from chunks
    texts = [chunk["text"] for chunk in chunks]

    # Generate embeddings
    vectors = model.encode(
        texts,
        normalize_embeddings=True
    )

    # Attach embeddings to chunks
    embedded_chunks = []

    for chunk, vector in zip(chunks, vectors):
        embedded_chunks.append({
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "embedding": vector.tolist()
        })

    return embedded_chunks
