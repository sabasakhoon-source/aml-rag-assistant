
from src.document_processor import load_pdf
from src.chunking import create_chunks
from src.embeddings import generate_embeddings

# Load PDF
pages = load_pdf("data/AML_KYC_Practice_Policy.pdf")

# Create chunks
chunks = create_chunks(pages)

# Generate embeddings
embedded_chunks = generate_embeddings(chunks)

print("Total embedded chunks:", len(embedded_chunks))

print("\nFirst embedding:")
print(embedded_chunks[0]["embedding"][:10])

print("\nEmbedding dimensions:")
print(len(embedded_chunks[0]["embedding"]))
