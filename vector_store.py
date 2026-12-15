import os
import re
import chromadb
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
chroma_client = chromadb.PersistentClient(path="./chroma_db")


def get_embeddings(texts: list[str]) -> list[list[float]]:
    vectors = embedder.encode(texts, show_progress_bar=False)
    return vectors.tolist()


def index_chunks(chunks: list[dict], collection_name: str = "pdf_docs"):
    if not chunks:
        return

    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    ids = [c["id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    vectors = get_embeddings(texts)

    collection.upsert(
        ids=ids,
        embeddings=vectors,
        documents=texts,
        metadatas=metadatas
    )


def search_similar_chunks(
    query: str,
    collection_name: str = "pdf_docs",
    top_k: int = 8,
    source_filter: str | None = None
) -> list[dict]:
    collection = chroma_client.get_collection(name=collection_name)
    total_records = collection.count()
    if total_records == 0:
        return []

    query_vector = get_embeddings([query])[0]
    where_clause = {"source": source_filter} if source_filter else None

    if where_clause:
        matching_docs = collection.get(where=where_clause, include=[])
        available_count = len(matching_docs["ids"])
    else:
        available_count = total_records

    if available_count == 0:
        return []

    candidate_k = min(max(top_k * 3, 18), available_count)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=candidate_k,
        where=where_clause,
        include=["documents", "metadatas", "distances"]
    )

    if not results["ids"] or not results["ids"][0]:
        return []

    stop_words = {
        "what", "which", "where", "when", "that", "this", "with",
        "from", "have", "about", "into", "report", "document", "explain", "describe", "tell"
    }
    keywords = [w for w in re.findall(r"\b\w+\b", query.lower()) if len(w) > 3 and w not in stop_words]

    retrieved = []
    for i in range(len(results["ids"][0])):
        doc_text = results["documents"][0][i]
        base_distance = results["distances"][0][i]
        doc_lower = doc_text.lower()

        keyword_hits = sum(1 for kw in keywords if kw in doc_lower)
        adjusted_distance = max(0.0, base_distance - (0.03 * keyword_hits))

        retrieved.append({
            "id": results["ids"][0][i],
            "text": doc_text,
            "metadata": results["metadatas"][0][i],
            "distance": round(adjusted_distance, 4)
        })

    retrieved.sort(key=lambda x: x["distance"])
    return retrieved[:top_k]


def search_deep_context(
    queries: list[str],
    collection_name: str = "pdf_docs",
    top_k: int = 12,
    source_filter: str | None = None
) -> list[dict]:
    """
    Runs hybrid search across multiple expanded query phrasings, deduplicates results,
    and expands context with adjacent chunks so explanations spanning page boundaries stay intact.
    """
    best_by_id = {}

    for q in queries:
        matches = search_similar_chunks(
            q,
            collection_name=collection_name,
            top_k=top_k,
            source_filter=source_filter
        )
        for m in matches:
            cid = m["id"]
            if cid not in best_by_id or m["distance"] < best_by_id[cid]["distance"]:
                best_by_id[cid] = m

    ranked_chunks = sorted(best_by_id.values(), key=lambda x: x["distance"])[:top_k]

    # Pull immediate neighbor chunks (next chunk index on same page or next page) for top 4 matches
    collection = chroma_client.get_collection(name=collection_name)
    neighbor_ids = set()
    for top_chunk in ranked_chunks[:4]:
        src = top_chunk["metadata"]["source"]
        pg = top_chunk["metadata"]["page"]
        cidx = top_chunk["metadata"]["chunk_index"]
        neighbor_ids.add(f"{src}_p{pg}_c{cidx + 1}")
        neighbor_ids.add(f"{src}_p{pg + 1}_c0")

    missing_neighbors = [nid for nid in neighbor_ids if nid not in best_by_id]
    if missing_neighbors:
        neighbor_data = collection.get(ids=missing_neighbors, include=["documents", "metadatas"])
        for i in range(len(neighbor_data["ids"])):
            nid = neighbor_data["ids"][i]
            best_by_id[nid] = {
                "id": nid,
                "text": neighbor_data["documents"][i],
                "metadata": neighbor_data["metadatas"][i],
                "distance": 0.50  # Contextual continuation score
            }

    # Sort final selected passages in natural reading order (by source, page, chunk_index)
    final_chunks = sorted(
        best_by_id.values(),
        key=lambda x: (x["distance"])
    )[: top_k + 4]

    final_chunks.sort(key=lambda x: (x["metadata"]["source"], x["metadata"]["page"], x["metadata"]["chunk_index"]))
    return final_chunks