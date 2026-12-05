"""Hybrid retrieval: FAISS semantic search + BM25 keyword search.

The two ranked result lists are combined with Reciprocal Rank Fusion (RRF).
This module does not change document loading, chunking, or the saved FAISS index.
"""

import re
from typing import List, Tuple

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> List[str]:
    """Simple, consistent tokenization for academic text and technical terms."""
    return re.findall(r"[a-zA-Z0-9_+#.-]+", (text or "").lower())


def _document_key(doc: Document):
    metadata = doc.metadata or {}
    source = (
        metadata.get("file_name")
        or metadata.get("source")
        or "Uploaded document"
    )
    page = metadata.get("page_number", metadata.get("page"))
    return (str(source), str(page), doc.page_content.strip())


def _all_indexed_documents(vector_store) -> List[Document]:
    """Read the Documents already stored in this FAISS index."""
    docstore = getattr(vector_store, "docstore", None)
    stored = getattr(docstore, "_dict", None)
    if not isinstance(stored, dict):
        raise RuntimeError(
            "Could not read documents from the FAISS docstore. "
            "Check that the uploaded FAISS index is valid."
        )

    documents = []
    seen = set()
    for doc in stored.values():
        if not isinstance(doc, Document):
            continue
        key = _document_key(doc)
        if key in seen or not _tokenize(doc.page_content):
            continue
        seen.add(key)
        documents.append(doc)
    return documents


def reciprocal_rank_fusion(
    ranked_lists: List[List[Document]],
    rrf_k: int = 60,
) -> List[Tuple[Document, float]]:
    """Merge ranked lists; documents appearing in both lists gain a higher score."""
    scores = {}
    documents_by_key = {}

    for ranked_docs in ranked_lists:
        for rank, doc in enumerate(ranked_docs, start=1):
            key = _document_key(doc)
            documents_by_key[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    ordered_keys = sorted(scores, key=scores.get, reverse=True)
    return [(documents_by_key[key], scores[key]) for key in ordered_keys]


def hybrid_search(
    vector_store,
    question: str,
    semantic_k: int = 10,
    keyword_k: int = 10,
    rrf_k: int = 60,
) -> List[Tuple[Document, float]]:
    """Return documents ranked using both FAISS and BM25."""
    question_tokens = _tokenize(question)
    if not question_tokens:
        return []

    # Semantic retrieval using the existing FAISS vector store.
    semantic_docs = vector_store.similarity_search(question, k=semantic_k)

    # Keyword retrieval over all chunks already present in the FAISS docstore.
    documents = _all_indexed_documents(vector_store)
    if not documents:
        return [(doc, 1.0 / (rrf_k + rank))
                for rank, doc in enumerate(semantic_docs, start=1)]

    tokenized_corpus = [_tokenize(doc.page_content) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    keyword_scores = bm25.get_scores(question_tokens)

    keyword_ranked_indices = sorted(
        range(len(documents)),
        key=lambda index: float(keyword_scores[index]),
        reverse=True,
    )
    keyword_docs = [
        documents[index]
        for index in keyword_ranked_indices[:keyword_k]
        if float(keyword_scores[index]) > 0
    ]

    # RRF works with ranks rather than raw FAISS distances or BM25 scores,
    # so scores from the two different retrieval systems are comparable.
    return reciprocal_rank_fusion(
        [semantic_docs, keyword_docs],
        rrf_k=rrf_k,
    )
