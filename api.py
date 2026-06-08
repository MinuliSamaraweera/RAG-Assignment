
#api.py - FastAPI endpoint for the Intelligent RAG Policy System

"""
Run with:
    uvicorn api:app --reload --port 8000
"""

#Import Required Libraries
import os
from typing import List, Dict, Any, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from retrieval import retrieve, CONFIDENCE_THRESHOLD

#Create FASTAPI application
app = FastAPI(title="Intelligent RAG Policy API", version="1.0.0")

#Configuartion
USE_LLM = os.getenv("USE_LLM", "false").lower() == "true"

#OpenAI is imported only if LLM mode is enabled.
if USE_LLM:
    from openai import OpenAI
    llm_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

#Request and Response models (Pydantic Schemas)
class QueryContext(BaseModel):
    environment: Optional[str] = None
    region:      Optional[str] = None

class QueryRequest(BaseModel):
    question:       str
    context:        QueryContext = QueryContext()
    user_clearance: List[str]   = ["internal"]

class SourceDoc(BaseModel):
    id:         int
    title:      str
    relevance:  float
    confidence: float

class ConflictResolution(BaseModel):
    excluded_docs: List[int]
    reason:        str

class QueryResponse(BaseModel):
    answer:              str
    sources:             List[SourceDoc]
    overall_confidence:  float
    applied_filters:     List[str]
    conflict_resolution: Optional[ConflictResolution] = None
    security_notice:     Optional[str] = None


#LLM Answer Generation
def generate_answer_llm(question: str, docs: List[Dict[str, Any]], context: Dict) -> str:
    policy_text = "\n\n".join(
        f"[Doc {d['id']}] {d['title']}\n{d['content']}" for d in docs
    )
    response = llm_client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": (
                "You are an enterprise policy assistant. "
                "Answer using ONLY the policy documents provided. "
                "Cite document IDs where relevant. "
                "If not a policy question, say so clearly."
            )},
            {"role": "user", "content": (
                f"Context: {context}\n\nPolicy Documents:\n{policy_text}\n\nQuestion: {question}"
            )},
        ],
        temperature=0,
        max_tokens=600,
    )
    return response.choices[0].message.content.strip()

#Template andwer generation
def generate_answer_template(question: str, docs: List[Dict[str, Any]]) -> str:
    """Fallback: summarise matched docs without an LLM."""
    if not docs:
        return "No relevant policy documents found."
    lines = [f"Based on the following policy documents:\n"]
    for d in docs:
        lines.append(f"• [Doc {d['id']}] {d['title']}: {d['content']}")
    return "\n".join(lines)


#Main Query Endpoint(Route)
@app.post("/query", response_model=QueryResponse)
def query_policies(req: QueryRequest):
    ctx    = req.context.model_dump()
    result = retrieve(
        question       = req.question,
        context        = ctx,
        user_clearance = req.user_clearance,
        top_k          = 5,
    )

    blocked_ids  = result["blocked_ids"]
    answer_docs  = result["answer_docs"]
    overall_conf = result["overall_confidence"]

    security_notice = (
        f"Document(s) {blocked_ids} require 'highly-confidential' clearance and have been excluded."  #Security Notice
        if blocked_ids else None
    )

    if blocked_ids and not answer_docs:
        return QueryResponse(
            answer             = "Access denied: Some relevant policies require higher clearance.", #Access denied check
            sources            = [],
            overall_confidence = 0.0,
            applied_filters    = result["applied_filters"],
            security_notice    = security_notice,
        )

    if result["low_confidence"]: #Generate Answer
        answer = "Insufficient policy certainty – no reliable policy match found for your query."
    elif USE_LLM:
        answer = generate_answer_llm(req.question, answer_docs, ctx)
    else:
        answer = generate_answer_template(req.question, answer_docs)

    sources = [
        SourceDoc(id=d["id"], title=d["title"], relevance=d["relevance"], confidence=d["confidence"]) #Build source list
        for d in answer_docs
    ]

    excluded = result["excluded_docs"] #Handle ocument conflicts
    conflict = ConflictResolution(
        excluded_docs = [e["id"] for e in excluded],
        reason        = "; ".join(f"Doc {e['id']} ({e['title']}) superseded" for e in excluded),
    ) if excluded else None

    return QueryResponse(
        answer             = answer,
        sources            = sources,
        overall_confidence = overall_conf,
        applied_filters    = result["applied_filters"],     #return final response
        conflict_resolution= conflict,
        security_notice    = security_notice,
    )


@app.get("/health")
def health():
    return {"status": "ok"}
