
from sentence_transformers import SentenceTransformer

# Load a local embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Text we want to convert into an embedding
text = "Customer due diligence is important in AML."

# Generate embedding
embedding = model.encode(text)

# Display results
print("Embedding generated successfully!")
print("Number of dimensions:", len(embedding))
print("First 5 values:", embedding[:5])
