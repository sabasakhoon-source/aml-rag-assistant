
import os
import uuid

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

load_dotenv()

COLLECTION_NAME = "aml_knowledge_base"
VECTOR_NAME = "dense"


def _connect_qdrant():
    """Connect to the existing Qdrant Cloud collection."""

    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")

    if not url or not api_key:
        raise ValueError(
            "QDRANT_URL or QDRANT_API_KEY is missing. "
            "Check your local .env file."
        )

    return QdrantClient(url=url, api_key=api_key)


def store_embeddings(embedded_chunks, document_id):
    """Store document chunks and embeddings in the existing Qdrant collection."""

    client = _connect_qdrant()

    try:
        client.get_collection(COLLECTION_NAME)

        points = []

        for chunk in embedded_chunks:
            metadata = chunk["metadata"].copy()

            page = metadata["page"]
            chunk_index = metadata["chunk_index"]

            # Preserve the original ChromaDB ID format.
            chroma_id = (
                f"{document_id}_page_{page}_chunk_{chunk_index}"
            )

            # Use the same deterministic ID strategy as migration.
            point_id = str(
                uuid.uuid5(uuid.NAMESPACE_URL, chroma_id)
            )

            metadata["document_id"] = document_id

            payload = {
                "chroma_id": chroma_id,
                "text": chunk["text"],
                **metadata,
            }

            vector = [
                float(value) for value in chunk["embedding"]
            ]

            if len(vector) != 384:
                raise ValueError(
                    f"Expected 384 embedding dimensions, "
                    f"received {len(vector)}."
                )

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={VECTOR_NAME: vector},
                    payload=payload,
                )
            )

        if points:
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=points,
                wait=True,
            )

        print(
            f"Stored {len(points)} chunks for {document_id} in Qdrant."
        )

        return client.get_collection(COLLECTION_NAME)

    finally:
        client.close()


def get_document_summary():
    """Return a summary of documents stored in Qdrant."""

    client = _connect_qdrant()

    try:
        client.get_collection(COLLECTION_NAME)

        document_summary = {}
        offset = None

        while True:
            records, next_offset = client.scroll(
                collection_name=COLLECTION_NAME,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for record in records:
                metadata = record.payload or {}

                document_id = metadata.get(
                    "document_id", "Unknown"
                )
                source = metadata.get("source", "Unknown")

                key = (document_id, source)

                if key not in document_summary:
                    document_summary[key] = {
                        "document_id": document_id,
                        "source": source,
                        "chunks": 0,
                        "pages": set(),
                    }

                document_summary[key]["chunks"] += 1

                page = metadata.get("page")

                if page is not None:
                    document_summary[key]["pages"].add(page)

            if next_offset is None:
                break

            offset = next_offset

        return [
            {
                "document_id": document["document_id"],
                "source": document["source"],
                "total_chunks": document["chunks"],
                "total_pages": len(document["pages"]),
            }
            for document in document_summary.values()
        ]

    finally:
        client.close()


def delete_document(document_id):
    """Delete only the chunks belonging to the selected document."""

    client = _connect_qdrant()

    try:
        client.get_collection(COLLECTION_NAME)

        point_ids = []
        offset = None

        # Scroll and match locally to avoid depending on
        # a Qdrant payload index for document_id.
        while True:
            records, next_offset = client.scroll(
                collection_name=COLLECTION_NAME,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for record in records:
                metadata = record.payload or {}

                if metadata.get("document_id") == document_id:
                    point_ids.append(record.id)

            if next_offset is None:
                break

            offset = next_offset

        if not point_ids:
            return 0

        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.PointIdsList(
                points=point_ids
            ),
            wait=True,
        )

        print(
            f"Deleted {len(point_ids)} chunks for {document_id}."
        )

        return len(point_ids)

    finally:
        client.close()
