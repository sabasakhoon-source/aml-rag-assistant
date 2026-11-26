
from src.document_processor import load_pdf
from src.chunking import create_chunks
from src.embeddings import generate_embeddings
from src.vector_store import store_embeddings

# 1. Load PDF
pages = load_pdf("data/AML_KYC_Practice_Policy.pdf")

# 2. Create chunks
chunks = create_chunks(pages)

# 3. Generate embeddings
embedded_chunks = generate_embeddings(chunks)

# 4. Store embeddings
collection = store_embeddings(embedded_chunks)

# 5. Verify storage
print("Total records stored:", collection.count())

# 6. Retrieve one record
results = collection.get(
    ids=["chunk_0"],
    include=["documents", "metadatas"]
)

print("\nFirst stored document:")
print(results["documents"][0])

print("\nFirst stored metadata:")
print(results["metadatas"][0])
