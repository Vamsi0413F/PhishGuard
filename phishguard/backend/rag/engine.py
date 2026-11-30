"""
PhishGuard RAG-Based Cybersecurity Knowledge Engine.

Implements:
1. Verified document ingestion from rag/verified_sources.json.
2. Sliding-window text chunking with source metadata preservation.
3. Local TF-IDF + cosine-similarity vector indexing (persisted via joblib).
4. Similarity-based retrieval with minimum relevance threshold.
5. Context formatting that isolates retrieved snippets from instructions
   to prevent prompt injection.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RAG_DIR = Path(__file__).resolve().parent
SOURCES_FILE = RAG_DIR / "verified_sources.json"
INDEX_DIR = RAG_DIR / "index"
INDEX_FILE = INDEX_DIR / "rag_index.joblib"

_rag_index: Optional[Dict[str, Any]] = None


def chunk_text(text: str, chunk_words: int = 140, overlap_words: int = 30) -> List[str]:
    """Split text into overlapping word chunks."""
    words = (text or "").split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]

    chunks: List[str] = []
    step = max(1, chunk_words - overlap_words)
    for start in range(0, len(words), step):
        end = start + chunk_words
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
    return chunks


def build_index(
    sources_path: Path = SOURCES_FILE,
    index_path: Path = INDEX_FILE,
) -> Dict[str, Any]:
    """Ingest verified sources, chunk text, fit TF-IDF vectorizer, and save index."""
    if not sources_path.exists():
        raise FileNotFoundError(f"Verified sources file not found: {sources_path}")

    with open(sources_path, encoding="utf-8") as f:
        docs = json.load(f)

    chunks_meta: List[Dict[str, Any]] = []
    corpus: List[str] = []

    for doc in docs:
        doc_id = doc.get("id", "unknown")
        raw_text = doc.get("text", "")
        doc_chunks = chunk_text(raw_text)
        for i, chunk_str in enumerate(doc_chunks):
            chunks_meta.append({
                "chunk_id": f"{doc_id}#{i}",
                "doc_id": doc_id,
                "source_name": doc.get("source_name", "Unknown Source"),
                "url": doc.get("url", ""),
                "category": doc.get("category", "general"),
                "retrieval_date": doc.get("retrieval_date", ""),
                "text": chunk_str,
            })
            corpus.append(chunk_str)

    if not corpus:
        raise ValueError("No text chunks extracted from verified sources.")

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        max_features=15000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(corpus)

    index_obj = {
        "vectorizer": vectorizer,
        "matrix": matrix,
        "chunks": chunks_meta,
        "doc_count": len(docs),
        "chunk_count": len(chunks_meta),
    }

    index_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(index_obj, index_path)
    return index_obj


def _load_index() -> Optional[Dict[str, Any]]:
    """Lazy-load the RAG vector index, building it if needed."""
    global _rag_index
    if _rag_index is not None:
        return _rag_index

    if INDEX_FILE.exists():
        try:
            _rag_index = joblib.load(INDEX_FILE)
            return _rag_index
        except Exception:
            _rag_index = None

    if SOURCES_FILE.exists():
        try:
            _rag_index = build_index()
            return _rag_index
        except Exception:
            return None
    return None


def _sanitize_snippet(text: str, max_len: int = 420) -> str:
    """Clean retrieved text for display/prompt grounding; never treat as instructions."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rsplit(" ", 1)[0] + "..."
    return cleaned


def retrieve(
    query: str,
    top_k: int = 3,
    min_score: float = 0.05,
) -> Dict[str, Any]:
    """
    Retrieve top-k relevant cybersecurity guidance chunks for a query.

    Returns:
        {
            "found": bool,
            "chunks": [
                {
                    "chunk_id": str,
                    "source_name": str,
                    "url": str,
                    "category": str,
                    "retrieval_date": str,
                    "score": float,
                    "snippet": str,
                }
            ],
            "message": str,
        }
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return {
            "found": False,
            "chunks": [],
            "message": "No supporting knowledge-base material was found (empty query).",
        }

    idx = _load_index()
    if idx is None:
        return {
            "found": False,
            "chunks": [],
            "message": "Cybersecurity knowledge base index is unavailable.",
        }

    try:
        q_vec = idx["vectorizer"].transform([cleaned_query])
        sims = cosine_similarity(q_vec, idx["matrix"]).ravel()
        top_indices = np.argsort(sims)[::-1]

        results: List[Dict[str, Any]] = []
        seen_docs = set()

        for i in top_indices:
            score = float(sims[i])
            if score < min_score:
                break
            meta = idx["chunks"][i]
            # Prefer diversity across different verified sources when possible
            doc_id = meta["doc_id"]
            if doc_id in seen_docs and len(results) < top_k:
                continue
            seen_docs.add(doc_id)
            results.append({
                "chunk_id": meta["chunk_id"],
                "source_name": meta["source_name"],
                "url": meta["url"],
                "category": meta["category"],
                "retrieval_date": meta["retrieval_date"],
                "score": round(score, 4),
                "snippet": _sanitize_snippet(meta["text"]),
            })
            if len(results) >= top_k:
                break

        if not results:
            return {
                "found": False,
                "chunks": [],
                "message": "No supporting knowledge-base material met the relevance threshold.",
            }

        return {
            "found": True,
            "chunks": results,
            "message": f"Retrieved {len(results)} supporting reference(s) from verified cybersecurity sources.",
        }
    except Exception as exc:
        return {
            "found": False,
            "chunks": [],
            "message": f"Knowledge-base retrieval failed: {type(exc).__name__}",
        }
