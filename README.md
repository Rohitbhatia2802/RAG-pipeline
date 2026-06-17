# 📖 RAG Pipeline — TechNova HR Assistant

A complete Retrieval-Augmented Generation (RAG) pipeline built with:
- **FastEmbed** — local embeddings (no API key needed)
- **Qdrant** — local vector database (no server needed)
- **LLaMA 3.3 70B** — via OpenRouter (free)

---

## 📁 Project Structure

```
rag_pipeline/
├── data.txt          ← The dataset (TechNova company handbook)
├── ingest.py         ← Step 1: chunk + embed + store in Qdrant
├── retrieve.py       ← Step 2: embed query + search Qdrant
├── rag_pipeline.py   ← Step 3: full pipeline (retrieve + LLM answer)
└── requirements.txt
```

---

## ⚙️ Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your OpenRouter API key
Open `rag_pipeline.py` and set:
```python
OPENROUTER_API_KEY = "sk-or-..."
```

### 3. Run ingestion FIRST (only once)
```bash
python ingest.py
```
This reads `data.txt`, creates chunks, generates embeddings, and saves to `./qdrant_db/`.

### 4. Run the RAG pipeline
```bash
python rag_pipeline.py
```

### 5. (Optional) Test retrieval alone
```bash
python retrieve.py
```

---

## 💬 Example

```
You: How many sick leaves do employees get?

🔍 Searching handbook...

🤖 Assistant: TechNova provides 12 days of Sick Leave (SL) per year.
These are non-encashable, meaning they cannot be converted to cash
at the end of the year.
```

```
You: What is the salary of the CEO?

🤖 Assistant: I don't have that information in the company handbook.
```
The second response shows RAG working correctly — it refuses to guess!

---

## 🧠 How RAG Works (Summary)

```
INGEST (run once):
  data.txt → split into chunks → FastEmbed → vectors → Qdrant

QUERY (every time):
  Question → FastEmbed → query vector
           → Qdrant search → Top-3 similar chunks
           → Build prompt: chunks + question
           → LLaMA answers using ONLY the chunks
           → Answer printed to user
```

---

## 🔧 Tuning Parameters

| Parameter | File | Default | Effect |
|---|---|---|---|
| `CHUNK_SIZE` | ingest.py | 200 words | Larger = more context per chunk |
| `CHUNK_OVERLAP` | ingest.py | 40 words | Higher = less info lost at boundaries |
| `TOP_K` | rag_pipeline.py | 3 | More chunks = more context for LLM |
| `SCORE_THRESHOLD` | rag_pipeline.py | 0.3 | Higher = stricter matching |
| `temperature` | rag_pipeline.py | 0.1 | Lower = more factual answers |
