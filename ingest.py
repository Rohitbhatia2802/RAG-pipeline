"""
STEP 1 — ingest.py
====================
This script reads your dataset (data.txt), splits it into small chunks,
converts each chunk into a vector using FastEmbed, and stores everything
in a local Qdrant vector database.

Run this ONCE before running rag_pipeline.py:
    python ingest.py

What happens inside:
--------------------
  data.txt
     ↓
  Split into overlapping chunks (e.g. 200 words each)
     ↓
  FastEmbed converts each chunk → vector (list of 384 numbers)
     ↓
  Qdrant stores (vector + original text) for each chunk
"""

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from fastembed import TextEmbedding
import os
import uuid

# ── Configuration ──────────────────────────────────────────
DATA_FILE        = "data.txt"        # your dataset
QDRANT_PATH      = "./qdrant_db"     # local folder where Qdrant saves data
COLLECTION_NAME  = "company_handbook"
CHUNK_SIZE       = 200               # words per chunk
CHUNK_OVERLAP    = 40                # words shared between consecutive chunks
EMBEDDING_MODEL  = "BAAI/bge-small-en-v1.5"  # free, runs locally, 384 dimensions
VECTOR_SIZE      = 384               # must match the embedding model output


# ── STEP 1A: Load the text file ────────────────────────────
print("📄 Loading dataset...")
with open(DATA_FILE, "r", encoding="utf-8") as f:
    full_text = f.read()

print(f"   Loaded {len(full_text)} characters from {DATA_FILE}")


# ── STEP 1B: Split text into overlapping chunks ────────────
# Why overlap? So that if an answer spans two chunks,
# we don't lose context at the boundary.

def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split text into overlapping word-based chunks.
    
    Example with chunk_size=5, overlap=2:
      words = [A, B, C, D, E, F, G, H]
      chunk1 = [A, B, C, D, E]
      chunk2 = [D, E, F, G, H]   ← D,E repeated (overlap)
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap   # move forward by (chunk_size - overlap)

    return chunks

chunks = split_into_chunks(full_text, CHUNK_SIZE, CHUNK_OVERLAP)
print(f"   Split into {len(chunks)} chunks (size={CHUNK_SIZE} words, overlap={CHUNK_OVERLAP})")


# ── STEP 1C: Generate embeddings using FastEmbed ───────────
# FastEmbed runs the embedding model LOCALLY on your machine.
# No API key needed. First run downloads the model (~130MB).
print(f"\n🔢 Generating embeddings using '{EMBEDDING_MODEL}'...")
print("   (First run downloads the model — ~130MB, please wait)")

embedder = TextEmbedding(model_name=EMBEDDING_MODEL)

# embed_documents returns a generator — convert to list
vectors = list(embedder.embed(chunks))
print(f"   Generated {len(vectors)} vectors of size {len(vectors[0])}")


# ── STEP 1D: Store in Qdrant ───────────────────────────────
# Qdrant is our vector database. We use it in LOCAL mode —
# data is saved to a folder on your disk (no server needed).
print(f"\n💾 Storing in Qdrant (local path: {QDRANT_PATH})...")

client = QdrantClient(path=QDRANT_PATH)

# Delete collection if it already exists (fresh start)
existing = [c.name for c in client.get_collections().collections]
if COLLECTION_NAME in existing:
    client.delete_collection(COLLECTION_NAME)
    print(f"   Deleted existing collection '{COLLECTION_NAME}'")

# Create a new collection
# Distance.COSINE = measure similarity by angle between vectors
client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
)

# Build Qdrant points — each point has:
#   id      : unique identifier
#   vector  : the embedding (list of 384 numbers)
#   payload : the original text chunk (so we can retrieve it later)
points = [
    PointStruct(
        id=str(uuid.uuid4()),      # random unique ID
        vector=vectors[i].tolist(),
        payload={"text": chunks[i], "chunk_index": i}
    )
    for i in range(len(chunks))
]

# Upload all points to Qdrant
client.upsert(collection_name=COLLECTION_NAME, points=points)

print(f"   ✅ Stored {len(points)} chunks in collection '{COLLECTION_NAME}'")
print(f"\n🎉 Ingestion complete! You can now run: python rag_pipeline.py")
