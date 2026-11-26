from src.document_processor import load_pdf, extract_metadata, clean_text

# Load our AML policy document
pages = load_pdf("data/AML_KYC_Practice_Policy.pdf")

# Display results
print("PDF loaded successfully!")
print("Total pages:", len(pages))

# Display first page
print("\nFirst page content:")
print(pages[0]["text"][:500])

# Test text cleaning

sample_text = "AML     & KYC\n\n\n\nPractice Policy"

cleaned = clean_text(sample_text)

print("\nOriginal text:")
print(repr(sample_text))

print("\nCleaned text:")
print(repr(cleaned))

# Test metadata extraction

full_text = "\n".join(
    page["text"] for page in pages
)

metadata = extract_metadata(full_text)

print("\nExtracted Metadata:")
print(metadata)