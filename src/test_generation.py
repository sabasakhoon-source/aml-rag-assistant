
from src.retrieval import retrieve_chunks
from src.generation import generate_answer


# Step 1: Ask a question
question = "Do the provided documents specify a mandatory minimum account balance for high-risk customers?"


# Step 2: Retrieve relevant documents
print("\nRetrieving AML documents...")

retrieval_results = retrieve_chunks(
    question,
    top_k=5
)

print("\nRetrieved document sources and distances:")

for index, (metadata, distance) in enumerate(
    zip(
        retrieval_results["metadatas"][0],
        retrieval_results["distances"][0]
    ),
    start=1
):
    print(f"\n--- Retrieved Chunk {index} ---")
    print("Source:", metadata["source"])
    print("Page:", metadata["page"])
    print("Distance:", round(distance, 4))

    print("\nRetrieved Text:")
    print(retrieval_results["documents"][0][index - 1])
    print("-" * 60)

# Step 3: Generate an answer using Ollama
print("\nChecking retrieved evidence and generating response...")

answer = generate_answer(
    question,
    retrieval_results
)


# Step 4: Display the answer
print("\n========== FINAL AML ANSWER ==========\n")

print(answer)
