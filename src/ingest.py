
from pathlib import Path
import chromadb
from src.document_processor import load_pdf, load_text, extract_metadata
from src.chunking import create_chunks
from src.embeddings import generate_embeddings
from src.vector_store import store_embeddings


def ingest_pdf(file_path):

    pdf_path = Path(file_path)

    print(f"\nProcessing: {pdf_path.name}")

    # Step 1: Load PDF
    pages = load_pdf(pdf_path)

    if not pages:
        print("No pages found.")
        return

    # Step 2: Extract document metadata
    full_text = "\n".join(
        page["text"] for page in pages
    )

    metadata = extract_metadata(full_text)

    # Step 3: Generate a stable document ID
    document_id = metadata.get(
        "document_id",
        pdf_path.stem
    )

    # Step 4: Create chunks
    chunks = create_chunks(pages)

    # Step 5: Attach document metadata
    for chunk in chunks:
        chunk["metadata"].update(metadata)

    # Step 6: Generate embeddings
    embedded_chunks = generate_embeddings(chunks)

    # Step 7: Store in ChromaDB
    collection = store_embeddings(
        embedded_chunks,
        document_id
    )

    print(f"Pages processed: {len(pages)}")
    print(f"Chunks created: {len(chunks)}")
    print(f"Total records in database: {collection.count()}")

    return collection


def ingest_txt(file_path):

    text_path = Path(file_path)

    print(f"\nProcessing TXT: {text_path.name}")

    # Step 1: Load TXT document
    pages = load_text(text_path)

    if not pages or not pages[0]["text"]:
        print("No text found.")
        return

    # Step 2: Extract metadata
    full_text = "\n".join(
        page["text"] for page in pages
    )

    metadata = extract_metadata(full_text)

    # Use a TXT-specific fallback ID
    document_id = metadata.get(
        "document_id",
        f"TXT-{text_path.stem}"
    )

    # Step 3: Create chunks
    chunks = create_chunks(pages)

    # Step 4: Attach metadata
    for chunk in chunks:
        chunk["metadata"].update(metadata)

    # Step 5: Generate embeddings
    embedded_chunks = generate_embeddings(chunks)

    # Step 6: Store in ChromaDB
    collection = store_embeddings(
        embedded_chunks,
        document_id
    )

    print(f"Chunks created: {len(chunks)}")
    print(f"Total records in database: {collection.count()}")

    return collection



def ingest_directory(directory_path):

    directory = Path(directory_path)

    pdf_files = list(directory.glob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF documents.")

    # Step 1: Check document IDs before ingestion
    document_ids = {}

    for pdf_file in pdf_files:

        pages = load_pdf(pdf_file)

        full_text = "\n".join(
            page["text"] for page in pages
        )

        metadata = extract_metadata(full_text)

        document_id = metadata.get(
            "document_id",
            pdf_file.stem
        )

        if document_id in document_ids:

            print(
                f"Duplicate document ID detected: {document_id}"
            )

            print("Ingestion cancelled to protect existing records.")

            return

        document_ids[document_id] = pdf_file.name

    # Step 2: Ingest only after all IDs pass validation
    for pdf_file in pdf_files:

        ingest_pdf(pdf_file)

    print("Directory ingestion completed.")

def ingest_uploaded_files(file_paths):
    """
    Ingest only the newly uploaded PDF files.
    """

    file_paths = [Path(file_path) for file_path in file_paths]

    print(f"New files received: {len(file_paths)}")

    # Check document IDs before ingestion
    document_ids = {}

    for pdf_file in file_paths:

        pages = load_pdf(pdf_file)

        full_text = "\n".join(
            page["text"] for page in pages
        )

        metadata = extract_metadata(full_text)

        document_id = metadata.get(
            "document_id",
            pdf_file.stem
        )

        if document_id in document_ids:
            raise ValueError(
                f"Duplicate document ID: {document_id}"
            )

        document_ids[document_id] = pdf_file.name

    # Check existing documents in ChromaDB
    client = chromadb.PersistentClient(path="./chroma_db")

    collection = client.get_or_create_collection(
      name="aml_policy_v2",
      metadata={"hnsw:space": "cosine"}
    )

    for document_id, filename in document_ids.items():

        existing_records = collection.get(
            where={"document_id": document_id},
            include=["metadatas"]
        )

        existing_sources = {
           metadata.get("source")
           for metadata in existing_records["metadatas"]
           if metadata.get("source")
        }

        if existing_sources and filename not in existing_sources:
           raise ValueError(
                f"Document ID collision: {document_id} "
                f"already belongs to {existing_sources}"
            )

    # Ingest only after all checks pass
    for pdf_file in file_paths:
        ingest_pdf(pdf_file)



if __name__ == "__main__":

    data_directory = Path("data")

    ingest_directory(data_directory)
