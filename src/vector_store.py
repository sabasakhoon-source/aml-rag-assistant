
import chromadb


def store_embeddings(embedded_chunks, document_id):

    # Connect to persistent ChromaDB
    client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    # Access or create collection
    collection = client.get_or_create_collection(
        name="aml_policy_v2",
        metadata={"hnsw:space": "cosine"}
    )

    # Remove previous chunks belonging to this document
    collection.delete(
        where={"document_id": document_id}
    )

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    # Prepare document data
    for index, chunk in enumerate(embedded_chunks):

        page = chunk["metadata"]["page"]
        chunk_index = chunk["metadata"]["chunk_index"]

        ids.append(f"{document_id}_page_{page}_chunk_{chunk_index}")

        documents.append(chunk["text"])

        embeddings.append(chunk["embedding"])

        metadata = chunk["metadata"].copy()
        metadata["document_id"] = document_id

        metadatas.append(metadata)

    # Store in ChromaDB
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"Stored {len(ids)} chunks for {document_id}")

    return collection
