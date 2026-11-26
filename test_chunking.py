
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load the PDF
pdf_path = "data/AML_KYC_Practice_Policy.pdf"
reader = PdfReader(pdf_path)

# 2. Create a text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# 3. Extract and split text page by page
all_chunks = []

for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""

    chunks = text_splitter.split_text(text)

    for chunk in chunks:
        all_chunks.append({
            "text": chunk,
            "page": page_number
        })

# 4. Display the results
print("Total chunks:", len(all_chunks))

for i, chunk in enumerate(all_chunks[:3], start=1):
    print(f"\n--- Chunk {i} | Page {chunk['page']} ---")
    print(chunk["text"])
