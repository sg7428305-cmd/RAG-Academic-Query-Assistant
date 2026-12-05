"""Cross-Encoder reranking for the Academic Query Assistant.

Hybrid retrieval finds candidate chunks. This module scores each
(question, chunk) pair jointly and returns the most relevant chunks first.
The model is loaded once per Python process and reused for later questions.
"""

from functools import lru_cache
from typing import List, Tuple

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _load_reranker() -> CrossEncoder:
    """Load and cache the Cross-Encoder model."""
    return CrossEncoder(RERANKER_MODEL, device="cpu")


def rerank_documents(
    question: str,
    ranked_documents: List[Tuple[Document, float]],
    top_k: int = 5,
) -> List[Tuple[Document, float]]:
    """Rerank hybrid candidates by Cross-Encoder relevance score.

    Args:
        question: The user's query.
        ranked_documents: Candidate (Document, retrieval_score) pairs.
        top_k: Maximum number of reranked documents to return.

    Returns:
        (Document, cross_encoder_score) pairs, highest score first.
    """
    question = (question or "").strip()
    if not question or not ranked_documents or top_k <= 0:
        return []

    # Remove duplicate chunks while preserving the candidate order.
    candidates = []
    seen = set()
    for item in ranked_documents:
        if not item:
            continue
        doc = item[0]
        if not isinstance(doc, Document):
            continue
        key = (
            str((doc.metadata or {}).get("source", "")),
            str((doc.metadata or {}).get("page_number", (doc.metadata or {}).get("page", ""))),
            doc.page_content.strip(),
        )
        if not doc.page_content.strip() or key in seen:
            continue
        seen.add(key)
        candidates.append(doc)

    if not candidates:
        return []

    model = _load_reranker()
    pairs = [[question, doc.page_content] for doc in candidates]
    scores = model.predict(pairs)

    scored_documents = [
        (doc, float(score))
        for doc, score in zip(candidates, scores)
    ]
    scored_documents.sort(key=lambda item: item[1], reverse=True)
    return scored_documents[:top_k]
