
from pypdf import PdfReader

# Load our AML policy PDF
pdf_path = "data/AML_KYC_Practice_Policy.pdf"

reader = PdfReader(pdf_path)

# Extract text from every page
for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text()

    print(f"\n--- Page {page_number} ---")
    print(text)
