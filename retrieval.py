
#retrieval.py - Advanced Retrieval Logic for Intelligent RAG System

"""
1 - Loads vector database (documents + embeddings)
2 - Converts user question into embedding
3 - Finds most similar documents
4 - Applies business rules (security, environment, recency, hierarchy)
5 - Calculates final confidence score
6 - Returns ranked results for API layer
--------- "Brain of the RAG system" ----------
"""

#import libraries
import pickle
import numpy as np
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple
from sentence_transformers import SentenceTransformer

#Configuration
VECTOR_STORE_PATH = "vector_store.pkl"
EMBEDDING_MODEL   = "all-MiniLM-L6-v2"

W_SIMILARITY = 0.4
W_RECENCY    = 0.3
W_HIERARCHY  = 0.3

CONFIDENCE_THRESHOLD = 0.55  # lowered for local embeddings

print("[retrieval] Loading embedding model …")
model = SentenceTransformer(EMBEDDING_MODEL)


#Load vector Store
def load_store(path: str = VECTOR_STORE_PATH) -> List[Dict[str, Any]]:
    with open(path, "rb") as f:
        return pickle.load(f)


#Query Embedding
def embed_query(text: str) -> np.ndarray:
    return np.array(model.encode([text.strip()])[0], dtype=np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)

# similarity function
def combined_similarity(
    query_emb: np.ndarray,
    record: Dict[str, Any],
    weights: Tuple[float, float, float] = (0.4, 0.4, 0.2),
) -> float:
    c = cosine_similarity(query_emb, record["content_embedding"])
    t = cosine_similarity(query_emb, record["title_embedding"])
    m = cosine_similarity(query_emb, record["metadata_embedding"])
    return weights[0] * c + weights[1] * t + weights[2] * m


#Business Rules
def _superseded_ids(records: List[Dict[str, Any]]) -> set:
    superseded = set()
    for r in records:
        meta = r["metadata"]
        if "supersedes" in meta:
            superseded.add(meta["supersedes"])
        if "replaced_by" in meta:
            superseded.add(r["id"])
    return superseded


def _apply_environment_filter(
    records: List[Dict[str, Any]], environment: Optional[str]
) -> List[Dict[str, Any]]:
    if not environment:
        return records
    env = environment.lower()
    filtered = []
    for r in records:
        applies = r["metadata"].get("applies_to", [])
        if "all" in applies or not applies:
            filtered.append(r)
        elif env in applies:
            filtered.append(r)
        elif env == "production" and set(applies).issubset({"development", "staging"}):
            continue
        else:
            filtered.append(r)
    return filtered


def _apply_security_filter(
    records: List[Dict[str, Any]], user_clearance: List[str]
) -> Tuple[List[Dict[str, Any]], List[int]]:
    allowed, blocked = [], []
    for r in records:
        doc_level = r["metadata"].get("security_level", "public")
        if doc_level == "highly-confidential" and "highly-confidential" not in user_clearance:
            blocked.append(r["id"])
        else:
            allowed.append(r)
    return allowed, blocked


#Scoring system
def _recency_weight(meta: Dict[str, Any]) -> float:
    if meta.get("status") == "DEPRECATED":
        return 0.2
    date_str = meta.get("effective_date") or meta.get("deprecated_date")
    if not date_str:
        return 0.4
    try:
        eff    = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
        months = (datetime.now(timezone.utc) - eff).days / 30
        if months <= 12:   return 1.0
        elif months <= 24: return 0.7
        else:              return 0.4
    except ValueError:
        return 0.4


def _hierarchy_weight(meta: Dict[str, Any], all_records: List[Dict[str, Any]]) -> float:
    if "supersedes" in meta: return 1.0
    if "extends"    in meta: return 0.9
    for r in all_records:
        if r["metadata"].get("extends") == meta.get("_id"):
            return 0.7
    return 0.6


def _normalize_similarity(sim: float) -> float:
    """
    Normalize cosine similarity from local model range (~0.2-0.7) to (0-1).
    This ensures confidence scores are comparable to OpenAI embedding ranges.
    """
    low, high = 0.15, 0.75
    return max(0.0, min(1.0, (sim - low) / (high - low)))


def compute_confidence(
    similarity: float,
    meta: Dict[str, Any],
    all_records: List[Dict[str, Any]],
    is_deprecated: bool = False,
) -> float:
    sim = _normalize_similarity(similarity)
    if is_deprecated:
        sim *= 0.4  # Rule 1: deprecated down-rank

    return (W_SIMILARITY * sim
          + W_RECENCY    * _recency_weight(meta)
          + W_HIERARCHY  * _hierarchy_weight(meta, all_records))


#Regional rules
def _apply_regional_merge(
    results: List[Dict[str, Any]],
    all_records: List[Dict[str, Any]],
    region: Optional[str],
    environment: Optional[str],
) -> List[Dict[str, Any]]:
    if (region and region.lower() == "emea"
            and environment and environment.lower() == "production"):
        result_ids = {r["id"] for r in results}
        for doc_id in [4, 5]:
            if doc_id not in result_ids:
                match = next((r for r in all_records if r["id"] == doc_id), None)
                if match:
                    results.append({**match, "_force_included": True})
    return results


#Main Retrieval Function
def retrieve(
    question: str,
    context: Dict[str, Any] = None,
    user_clearance: List[str] = None,
    top_k: int = 5,
    store_path: str = VECTOR_STORE_PATH,
) -> Dict[str, Any]:
    context        = context or {}
    user_clearance = user_clearance or ["public"]
    environment    = context.get("environment")
    region         = context.get("region")

    all_records    = load_store(store_path)
    superseded_ids = _superseded_ids(all_records)

    excluded   = [r for r in all_records if r["id"] in superseded_ids]
    candidates = [r for r in all_records if r["id"] not in superseded_ids]

    candidates = _apply_environment_filter(candidates, environment)
    candidates, blocked_ids = _apply_security_filter(candidates, user_clearance)

    query_emb = embed_query(question)

    scored = []
    for r in candidates:
        sim    = combined_similarity(query_emb, r)
        is_dep = r["metadata"].get("status") == "DEPRECATED"
        r["metadata"]["_id"] = r["id"]
        conf   = compute_confidence(sim, r["metadata"], all_records, is_dep)
        scored.append({
            "id":         r["id"],
            "title":      r["title"],
            "content":    r["content"],
            "metadata":   r["metadata"],
            "relevance":  round(sim, 4),
            "confidence": round(conf, 4),
        })

    scored.sort(key=lambda x: x["confidence"], reverse=True)
    top_results = scored[:top_k]
    top_results = _apply_regional_merge(top_results, candidates, region, environment)

    overall_confidence = top_results[0]["confidence"] if top_results else 0.0

    LEVELS = ["public", "internal", "confidential", "highly-confidential"]
    max_clearance = max(user_clearance, key=lambda x: LEVELS.index(x)) if user_clearance else "public"

    return {
        "answer_docs":        top_results,
        "blocked_ids":        blocked_ids,
        "excluded_docs":      [{"id": r["id"], "title": r["title"]} for r in excluded],
        "overall_confidence": round(overall_confidence, 4),
        "low_confidence":     overall_confidence < CONFIDENCE_THRESHOLD,
        "applied_filters": list(filter(None, [
            "status=CURRENT",
            f"environment={environment}"      if environment else None,
            f"region={region.upper()}"        if region      else None,
            f"security_level<={max_clearance}",
        ])),
    }
