
import chromadb
from sentence_transformers import SentenceTransformer


# Load the embedding model once and reuse it
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve_chunks(
    question,
    top_k=5,
    max_per_source=3,
    max_distance=0.80,
    metadata_filter=None
):

    # Convert question into an embedding
    question_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    # Connect to persistent ChromaDB
    client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    # Access the current AML collection
    collection = client.get_collection(
        name="aml_policy_v2"
    )
    if collection.count() == 0:
       raise ValueError(
        "The AML knowledge base is empty. Ingest documents first."
    )
   
    # Retrieve relevant chunks separately from each document
    all_sources = collection.get(
        include=["metadatas"]
    )

    available_sources = sorted({
        metadata["source"]
        for metadata in all_sources["metadatas"]
        if metadata.get("source")
    })

    print("AVAILABLE SOURCES:", available_sources)

    candidate_results = []

    for source in available_sources:

        where_filter = {"source": source}

        if metadata_filter:
           where_filter = {
            "$and": [
                 {"source": source},
                 metadata_filter
             ]
         }

        results = collection.query(
          query_embeddings=[question_embedding],
          n_results=min(max_per_source * 3, collection.count()),
          where=where_filter
        )

        print(f"SOURCE: {source} | DISTANCES: {results['distances'][0]}")

        candidate_results.append(results)

        
    # Combine candidate chunks from all documents
    all_candidates = []

    for result in candidate_results:

        for index, metadata in enumerate(result["metadatas"][0]):

            distance = result["distances"][0][index]

            # Reject weak matches
            if distance > max_distance:
                continue

            all_candidates.append({
                "id": result["ids"][0][index],
                "document": result["documents"][0][index],
                "metadata": metadata,
                "distance": distance
            })


    # Sort candidates by relevance
    all_candidates.sort(key=lambda item: item["distance"])


    # Select the best chunks while limiting source repetition
    selected_results = []
    source_counts = {}

    for candidate in all_candidates:

        source = candidate["metadata"].get("source", "Unknown source")

        if source_counts.get(source, 0) < max_per_source:

            selected_results.append(candidate)

            source_counts[source] = source_counts.get(source, 0) + 1

        if len(selected_results) == top_k:
            break


    # Convert results into the format expected by the app
    final_results = {
        "ids": [[item["id"] for item in selected_results]],
        "documents": [[item["document"] for item in selected_results]],
        "metadatas": [[item["metadata"] for item in selected_results]],
        "distances": [[item["distance"] for item in selected_results]]
    }

    return final_results
