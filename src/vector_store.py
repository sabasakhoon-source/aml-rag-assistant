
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


def get_document_summary():

    # Connect to persistent ChromaDB
    client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    # Access the current collection
    collection = client.get_collection(
        name="aml_policy_v2"
    )

    # Retrieve document metadata
    records = collection.get(
        include=["metadatas"]
    )

    document_summary = {}

    for metadata in records["metadatas"]:

        document_id = metadata.get("document_id", "Unknown")
        source = metadata.get("source", "Unknown")

        key = (document_id, source)

        if key not in document_summary:
            document_summary[key] = {
                "document_id": document_id,
                "source": source,
                "chunks": 0,
                "pages": set()
            }

        document_summary[key]["chunks"] += 1

        page = metadata.get("page")

        if page is not None:
            document_summary[key]["pages"].add(page)

    # Prepare a clean summary
    results = []

    for document in document_summary.values():
        results.append({
            "document_id": document["document_id"],
            "source": document["source"],
            "total_chunks": document["chunks"],
            "total_pages": len(document["pages"])
        })

    return results

def delete_document(document_id):
    """Remove all indexed chunks belonging to one document."""

    client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    collection = client.get_collection(
        name="aml_policy_v2"
    )

    # Find the chunks belonging to this document
    records = collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )

    document_chunk_ids = records["ids"]

    if not document_chunk_ids:
        return 0

    # Delete only this document's chunks
    collection.delete(
        ids=document_chunk_ids
    )

    return len(document_chunk_ids)
