
from src.document_processor import load_pdf
from src.chunking import create_chunks

# Load the second AML/KYC document
pages = load_pdf(
    "data/uploads/Fictional_AML_KYC_Customer_Due_Diligence_Standard.pdf"
)

# Create chunks
chunks = create_chunks(pages)

print("Total pages:", len(pages))
print("Total chunks:", len(chunks))

# Find chunks containing business-related information
for index, chunk in enumerate(chunks, start=1):
    text = chunk["text"].lower()

    if any(keyword in text for keyword in [
        "business customer",
        "business identity",
        "ownership and control",
        "complex structures"
    ]):
        print(f"\n--- Matching Chunk {index} ---")
        print("Page:", chunk["metadata"]["page"])
        print("Chunk index:", chunk["metadata"]["chunk_index"])
        print("Text:")
        print(chunk["text"])
