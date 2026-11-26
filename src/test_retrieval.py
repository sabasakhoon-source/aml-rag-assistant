
from src.retrieval import retrieve_chunks

questions = [
    "What information must be collected when onboarding a business customer?"
]

for question in questions:

    print("\n" + "=" * 80)
    print("QUESTION:", question)
    print("=" * 80)

    results = retrieve_chunks(
    question,
    top_k=5,
    max_per_source=3,
    max_distance=0.60
)

    for index, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][index]
        print("Metadata:", metadata)
        distance = results["distances"][0][index]

        print(f"\nResult {index + 1}")
        print("Source:", metadata.get("source"))
        print("Page:", metadata.get("page"))
        print("Distance:", round(distance, 4))
        print("Content:", document[:500])
