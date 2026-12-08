import math
import os
import re
from collections import defaultdict

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

load_dotenv()

COLLECTION_NAME = "aml_knowledge_base"
VECTOR_NAME = "dense"

# Load once and reuse, as in the existing ChromaDB implementation.
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def _metadata_matches(metadata, metadata_filter):
    """Apply a Chroma-style metadata filter locally."""
    if not metadata_filter:
        return True

    for key, condition in metadata_filter.items():
        if key == "$and":
            if not all(_metadata_matches(metadata, item) for item in condition):
                return False
            continue
        if key == "$or":
            if not any(_metadata_matches(metadata, item) for item in condition):
                return False
            continue

        actual = metadata.get(key)
        if isinstance(condition, dict):
            for operator, expected in condition.items():
                if operator == "$eq" and actual != expected:
                    return False
                elif operator == "$ne" and actual == expected:
                    return False
                elif operator == "$gt" and not (actual is not None and actual > expected):
                    return False
                elif operator == "$gte" and not (actual is not None and actual >= expected):
                    return False
                elif operator == "$lt" and not (actual is not None and actual < expected):
                    return False
                elif operator == "$lte" and not (actual is not None and actual <= expected):
                    return False
                elif operator == "$in" and actual not in expected:
                    return False
                elif operator == "$nin" and actual in expected:
                    return False
                elif operator == "$contains" and (
                    actual is None or expected not in actual
                ):
                    return False
        elif actual != condition:
            return False

    return True


def _connect_qdrant():
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if not url or not api_key:
        raise ValueError(
            "QDRANT_URL or QDRANT_API_KEY is missing. "
            "Add both values to your local .env file."
        )
    return QdrantClient(url=url, api_key=api_key)


def extract_requested_sections(question):
    """Detect explicitly requested numbered sections, e.g. 3.1 to 3.5."""
    sections = set()
    range_match = re.search(
        r"(\d+(?:\.\d+)+)\s*(?:to|-|–)\s*(\d+(?:\.\d+)+)",
        question,
        re.IGNORECASE,
    )

    if range_match:
        start_parts = range_match.group(1).split(".")
        end_parts = range_match.group(2).split(".")
        if (
            len(start_parts) == len(end_parts)
            and start_parts[:-1] == end_parts[:-1]
        ):
            prefix = ".".join(start_parts[:-1])
            first, last = int(start_parts[-1]), int(end_parts[-1])
            if 0 <= last - first <= 30:
                for number in range(first, last + 1):
                    sections.add(f"{prefix}.{number}")

    for match in re.findall(r"\b\d+(?:\.\d+)+\b", question):
        sections.add(match)
    return sections


def retrieve_chunks(
    question,
    top_k=5,
    max_per_source=3,
    max_distance=0.80,
    metadata_filter=None,
):
    if not question or not question.strip():
        raise ValueError("Please provide a question.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if max_per_source < 1:
        raise ValueError("max_per_source must be at least 1.")

    # 1. Embed the question with the same model used for ingestion.
    question_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True,
    ).tolist()

    # 2. Connect to the migrated Qdrant collection.
    client = _connect_qdrant()
    try:
        collection_info = client.get_collection(COLLECTION_NAME)
    except Exception as exc:
        raise ValueError(
            f"Could not access Qdrant collection '{COLLECTION_NAME}'. "
            "Check the collection name, URL, API key and network connection."
        ) from exc

    if collection_info.points_count == 0:
        raise ValueError("The AML knowledge base is empty. Ingest documents first.")

    # 3. Scroll all records for keyword and section-aware retrieval.
    all_chunks = []
    offset = None
    while True:
        records, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for record in records:
            payload = record.payload or {}
            original_id = payload.get("chroma_id", str(record.id))
            metadata = {
                key: value
                for key, value in payload.items()
                if key not in {"text", "chroma_id"}
            }
            if not _metadata_matches(metadata, metadata_filter):
                continue

            all_chunks.append({
                "id": original_id,
                "qdrant_id": record.id,
                "document": payload.get("text", ""),
                "metadata": metadata,
            })

        if next_offset is None:
            break
        offset = next_offset

    if not all_chunks:
        raise ValueError("No indexed documents match the supplied metadata filter.")

    # 4. Semantic retrieval. Qdrant cosine score is similarity; convert it
    # to cosine distance (1 - similarity) to preserve the old return contract.
    semantic_candidates = {}
    sources = sorted({
        item["metadata"].get("source", "Unknown")
        for item in all_chunks
    })
    candidate_limit = min(max(top_k * 5, 30), len(all_chunks))
    allowed_ids_by_source = defaultdict(set)
    for item in all_chunks:
        source = item["metadata"].get("source", "Unknown")
        allowed_ids_by_source[source].add(item["id"])

    for source in sources:
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=question_embedding,
            using=VECTOR_NAME,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=source),
                    )
                ]
            ),
            limit=candidate_limit,
            with_payload=True,
            with_vectors=False,
        )

        for point in results.points:
            payload = point.payload or {}
            original_id = payload.get("chroma_id", str(point.id))
            if original_id not in allowed_ids_by_source[source]:
                continue

            metadata = {
                key: value
                for key, value in payload.items()
                if key not in {"text", "chroma_id"}
            }
            semantic_candidates[original_id] = {
                "id": original_id,
                "document": payload.get("text", ""),
                "metadata": metadata,
                "distance": 1.0 - float(point.score),
            }

    # 5. Keyword retrieval (unchanged scoring approach).
    stop_words = {
        "what", "which", "when", "where", "why", "how",
        "are", "the", "is", "a", "an", "and", "or",
        "of", "in", "on", "to", "for", "from", "with",
        "does", "do", "this", "that", "these", "those",
        "explain", "describe", "list", "all", "each",
        "under", "sections", "section",
    }
    query_terms = {
        word.lower()
        for word in re.findall(r"[a-zA-Z0-9]+", question)
        if word.lower() not in stop_words and len(word) > 1
    }

    document_frequency = defaultdict(int)
    for chunk in all_chunks:
        words = {
            word.lower()
            for word in re.findall(r"[a-zA-Z0-9]+", chunk["document"])
        }
        for word in query_terms.intersection(words):
            document_frequency[word] += 1

    keyword_candidates = {}
    for chunk in all_chunks:
        text = chunk["document"].lower()
        words = {
            word.lower()
            for word in re.findall(r"[a-zA-Z0-9]+", text)
        }
        score = 0.0
        for term in query_terms.intersection(words):
            score += math.log(
                1 + len(all_chunks) / (1 + document_frequency[term])
            )
        if score > 0:
            keyword_candidates[chunk["id"]] = {
                **chunk,
                "keyword_score": score,
            }

    # 6. Section-aware retrieval (unchanged).
    requested_sections = extract_requested_sections(question)
    section_candidates = {}
    for chunk in all_chunks:
        for section in requested_sections:
            pattern = r"(?<![\d.])" + re.escape(section) + r"(?![\d.])"
            if re.search(pattern, chunk["document"]):
                section_candidates[chunk["id"]] = chunk
                break

    print("REQUESTED SECTIONS:", sorted(requested_sections))
    print("SEMANTIC CANDIDATES:", len(semantic_candidates))
    print("KEYWORD CANDIDATES:", len(keyword_candidates))
    print("SECTION MATCHES:", len(section_candidates))

    # 7. Reciprocal Rank Fusion (unchanged).
    combined = {
        chunk["id"]: {
            **chunk,
            "fusion_score": 0.0,
            "distance": 1.0,
        }
        for chunk in all_chunks
    }

    semantic_ranked = sorted(
        semantic_candidates.values(),
        key=lambda item: item["distance"],
    )
    keyword_ranked = sorted(
        keyword_candidates.values(),
        key=lambda item: item["keyword_score"],
        reverse=True,
    )

    for rank, item in enumerate(semantic_ranked, start=1):
        combined[item["id"]]["fusion_score"] += 1 / (60 + rank)
        combined[item["id"]]["distance"] = item["distance"]

    for rank, item in enumerate(keyword_ranked, start=1):
        combined[item["id"]]["fusion_score"] += 1 / (60 + rank)

    for item in section_candidates.values():
        combined[item["id"]]["fusion_score"] += 0.10

    # 8. Select section matches first, then remaining fused results.
    selected_results = []
    selected_ids = set()
    source_counts = defaultdict(int)
    ordered_sections = sorted(
        requested_sections,
        key=lambda value: [int(part) for part in value.split(".")],
    )

    for section in ordered_sections:
        for item in section_candidates.values():
            if item["id"] in selected_ids:
                continue
            pattern = r"(?<![\d.])" + re.escape(section) + r"(?![\d.])"
            if re.search(pattern, item["document"]):
                source = item["metadata"].get("source", "Unknown")
                if source_counts[source] < max_per_source:
                    selected_results.append({
                        **combined[item["id"]],
                        "distance": combined[item["id"]]["distance"],
                    })
                    selected_ids.add(item["id"])
                    source_counts[source] += 1
                break

    remaining_candidates = sorted(
        combined.values(),
        key=lambda item: item["fusion_score"],
        reverse=True,
    )

    for item in remaining_candidates:
        if item["id"] in selected_ids:
            continue
        source = item["metadata"].get("source", "Unknown")
        if source_counts[source] >= max_per_source:
            continue

        # Preserve the original semantic-only distance safeguard.
        if (
            item["id"] in semantic_candidates
            and item["distance"] > max_distance
            and item["id"] not in keyword_candidates
        ):
            continue

        selected_results.append(item)
        selected_ids.add(item["id"])
        source_counts[source] += 1
        if len(selected_results) >= top_k:
            break

    # 9. Keep the exact ChromaDB-compatible structure expected by app.py
    # and generation.py, so those modules do not need to change.
    final_results = {
        "ids": [[item["id"] for item in selected_results]],
        "documents": [[item["document"] for item in selected_results]],
        "metadatas": [[item["metadata"] for item in selected_results]],
        "distances": [[item["distance"] for item in selected_results]],
    }

    print("FINAL RETRIEVED CHUNKS:", len(selected_results))
    return final_results
