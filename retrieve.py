"""
STEP 2 — retrieve.py
======================
This script takes a user query, converts it to a vector using the SAME
FastEmbed model used during ingestion, then searches Qdrant for the
Top-K most similar chunks based on cosine similarity.

You can run this standalone to test retrieval:
    python retrieve.py

Or import the retrieve() function into rag_pipeline.py.
"""

from qdrant_client import QdrantClient
from fastembed import TextEmbedding

# ── Configuration (must match ingest.py) ───────────────────
QDRANT_PATH      = "./qdrant_db"
COLLECTION_NAME  = "company_handbook"
EMBEDDING_MODEL  = "BAAI/bge-small-en-v1.5"

TOP_K            = 3      # number of chunks to retrieve
SCORE_THRESHOLD  = 0.3    # minimum similarity score (0=no match, 1=perfect match)
                          # lower = more lenient, higher = stricter


# ── Load Qdrant client and embedding model ──────────────────
client   = QdrantClient(path=QDRANT_PATH)
embedder = TextEmbedding(model_name=EMBEDDING_MODEL)


def retrieve(query: str, top_k: int = TOP_K, threshold: float = SCORE_THRESHOLD) -> list[dict]:
    """
    Embed the query and retrieve the top-K most relevant chunks from Qdrant.

    How it works:
      1. Convert query text → vector using FastEmbed
      2. Search Qdrant: find stored vectors closest to query vector
      3. Filter by similarity threshold
      4. Return list of {text, score} dicts

    Args:
        query     : The user's question as a plain string
        top_k     : Max number of chunks to return
        threshold : Minimum cosine similarity score to include a result

    Returns:
        List of dicts: [{"text": "...", "score": 0.87}, ...]
    """
    # Step 1 — Embed the query (same model as ingestion!)
    query_vector = list(embedder.embed([query]))[0].tolist()

    # Step 2 — Search Qdrant for nearest neighbours
    response = client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    limit=top_k,
    score_threshold=threshold,
    with_payload=True,
)

    # Step 3 — Format results
    retrieved = []
    for hit in response.points:
        retrieved.append({
            "text":  hit.payload["text"],
            "score": round(hit.score, 4),
            "chunk_index": hit.payload.get("chunk_index", -1)
        })

    return retrieved


# ── Standalone test ─────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  🔍  Retrieval Test — TechNova Handbook")
    print("=" * 55)

    test_queries = [
        "How many sick leaves do employees get?",
        "What is the notice period for resignation?",
        "Does TechNova provide health insurance?",
    ]

    for query in test_queries:
        print(f"\n❓ Query: {query}")
        chunks = retrieve(query)

        if not chunks:
            print("   No relevant chunks found above the similarity threshold.")
        else:
            for i, c in enumerate(chunks, 1):
                print(f"\n   [{i}] Score: {c['score']}")
                print(f"       {c['text'][:200]}...")
