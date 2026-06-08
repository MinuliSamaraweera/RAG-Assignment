# Intelligent RAG Policy System

A production-ready Retrieval-Augmented Generation (RAG) system for enterprise policy management built with **OpenAI embeddings**, **NumPy-based vector search**, and a **FastAPI** REST endpoint.

---

## Architecture Overview

```
Docs.txt  ──►  ingest.py  ──►  vector_store.pkl
                                      │
                              retrieval.py  ◄──  api.py  ◄──  POST /query
                                      │
                               GPT-4o (answer synthesis)
```

---

## Setup

### 1. Prerequisites

- Python 3.10+
- An OpenAI API key

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set your OpenAI API key

```bash
export OPENAI_API_KEY="sk-..."
```

Or create a `.env` file:
```
OPENAI_API_KEY=sk-...
```

---

## Running the System

### Step 1: Ingest documents

This generates embeddings for all 15 policy documents and saves the vector store.

```bash
python ingest.py
```

Expected output:
```
[ingest] Loaded 15 documents from Docs.txt
[ingest] Generating title embeddings …
[ingest] Generating content embeddings …
[ingest] Generating metadata embeddings …
[ingest] ✓ Vector store saved → vector_store.pkl  (15 records)
```

### Step 2: Start the API server

```bash
uvicorn api:app --reload --port 8000
```

The API will be live at `http://localhost:8000`.  
Interactive docs: `http://localhost:8000/docs`

### Step 3: Run the test suite

```bash
python test_cases.py
```

---

## API Reference

### `POST /query`

**Request:**
```json
{
  "question": "What are database encryption requirements for EMEA production?",
  "context": {
    "environment": "production",
    "region": "emea"
  },
  "user_clearance": ["internal", "confidential"]
}
```

**Response:**
```json
{
  "answer": "All production databases must use AES-256 encryption…",
  "sources": [
    { "id": 7, "title": "Database Encryption Standards - UPDATED", "relevance": 0.94, "confidence": 0.91 }
  ],
  "overall_confidence": 0.91,
  "applied_filters": ["status=CURRENT", "environment=production", "region=EMEA", "security_level<=confidential"],
  "conflict_resolution": { "excluded_docs": [8], "reason": "Doc 8 (Database Encryption Standards) superseded by newer version(s)" },
  "security_notice": null
}
```

---

## Design Decisions

### Three Embeddings Per Document

Each document gets three separate embedding vectors — title, content, and metadata. Retrieval combines all three (40% content, 40% title, 20% metadata). This dramatically improves recall for queries that match on policy name, compliance tags, or environment metadata rather than prose content alone.

### Confidence Scoring Formula

```
confidence = 0.4 × similarity_score
           + 0.3 × recency_weight
           + 0.3 × hierarchy_weight
```

- **similarity_score** — cosine similarity from vector search
- **recency_weight** — penalises older / deprecated policies (0.2–1.0)
- **hierarchy_weight** — rewards superseding/extending docs (0.6–1.0)

Confidence below 0.7 returns `"Insufficient policy certainty"` instead of a speculative answer.

### Hard-Exclusion of Superseded Docs

Before any scoring, the system identifies all superseded document IDs by scanning `replaced_by` / `supersedes` metadata fields. These are permanently removed from the candidate pool — they never appear in results regardless of similarity score.

### EMEA Regional Merge

When `region=emea` + `environment=production`, both Doc 4 (global security standards) and Doc 5 (EMEA addendum) are force-included in results. This ensures users always get the complete picture rather than just the higher-scoring document.

### Security Clearance

Documents with `security_level: highly-confidential` are hidden completely when the user lacks that clearance level. The system returns a masked response and security notice without leaking any document content.

### Vector Search Implementation

Uses NumPy cosine similarity (no external vector DB required). For production scale, swap `vector_store.pkl` with Qdrant or Pinecone — the retrieval interface is identical.

---

## Known Limitations

1. **In-memory vector store** — `vector_store.pkl` loads all embeddings into RAM. For 10,000+ documents, migrate to Qdrant/Pinecone.
2. **No query expansion** — Misspellings or synonyms may reduce similarity. Could add HyDE (Hypothetical Document Embeddings) for better recall.
3. **Test 3 skipped** — The assessment document skips from Test 2 to Test 4; Test 3 is not defined.
4. **No streaming** — API responses are synchronous. Add SSE streaming for long LLM responses.
5. **Single-language** — Embeddings and answers are English-only.

---

## File Structure

```
rag_system/
├── Docs.txt              # Source policy documents (JSON)
├── ingest.py             # Embedding pipeline → vector_store.pkl
├── retrieval.py          # Retrieval logic, scoring, business rules
├── api.py                # FastAPI REST endpoint
├── test_cases.py         # Automated test suite (5 mandatory tests)
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

---

## Power BI Dashboard

See `PolicyDashboard.pbix` (submitted separately).

**Data source:** Export `Docs.txt` to CSV with columns:
`id, title, status, version, security_level, effective_date, applies_to, compliance_tags`

**Page 1 – Policy Overview:** KPI cards (Total / Current / Deprecated / Highly Confidential), Pie (Status distribution), Bar (By security level), Table (ID / Title / Status / Security Level).

**Page 2 – Compliance Insights:** Bar chart by compliance framework (SOC2, HIPAA, GDPR, PCI-DSS, ISO27001), Slicers for Status / Security Level / Environment.
