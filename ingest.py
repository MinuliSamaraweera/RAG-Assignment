
#ingest.py - Data Ingestion Pipeline for Intelligent RAG System

"""
What it does:
1 - Loads raw documents from a JSON file (Docs.txt)
2 - Converts text into vector embeddings using SentenceTransformer
3 - Creates embeddings for:
   - Title
   - Content
   - Metadata
4 - Stores everything in a local vector database (pickle file)

No API key is needed because it uses a free local model.
"""
#import required libraries
import json
import pickle
import numpy as np
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer

#Configuration
DOCS_PATH         = "Docs.txt"
VECTOR_STORE_PATH = "vector_store.pkl"
EMBEDDING_MODEL   = "all-MiniLM-L6-v2"   # free, runs locally (~90MB download)

# load the embedding model
print("[ingest] Loading embedding model …")
model = SentenceTransformer(EMBEDDING_MODEL)


#Helper function
def load_documents(path: str) -> List[Dict[str, Any]]:
    with open(path, "r") as f:
        docs = json.load(f)
    print(f"[ingest] Loaded {len(docs)} documents from {path}")
    return docs


def flatten_metadata(meta: Dict[str, Any]) -> str:
    parts = []
    for k, v in meta.items():
        if isinstance(v, list):
            v = ", ".join(str(x) for x in v) if v else "none"
        parts.append(f"{k}: {v}")
    return " | ".join(parts)


def get_embeddings_batch(texts: List[str]) -> List[np.ndarray]:
    vectors = model.encode(texts, show_progress_bar=False)
    return [np.array(v, dtype=np.float32) for v in vectors]


#Main Ingestion pipeline 
def ingest(docs_path: str = DOCS_PATH, store_path: str = VECTOR_STORE_PATH):
    docs = load_documents(docs_path)

    title_texts    = [d["title"]                      for d in docs]
    content_texts  = [d["content"]                    for d in docs]
    metadata_texts = [flatten_metadata(d["metadata"]) for d in docs]

    print("[ingest] Generating title embeddings …")
    title_embs    = get_embeddings_batch(title_texts)

    print("[ingest] Generating content embeddings …")
    content_embs  = get_embeddings_batch(content_texts)

    print("[ingest] Generating metadata embeddings …")
    metadata_embs = get_embeddings_batch(metadata_texts)

    records = []
    for i, doc in enumerate(docs):
        records.append({
            "id":                 doc["id"],
            "title":              doc["title"],
            "content":            doc["content"],
            "metadata":           doc["metadata"],
            "title_embedding":    title_embs[i],
            "content_embedding":  content_embs[i],
            "metadata_embedding": metadata_embs[i],
        })

    with open(store_path, "wb") as f:
        pickle.dump(records, f)

    print(f"[ingest] ✓ Vector store saved → {store_path}  ({len(records)} records)")
    return records


if __name__ == "__main__":
    ingest()
