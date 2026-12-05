"""Fast, local contextual enrichment for RAG chunks.

Adds document, page/slide/sheet, and section-heading context without making
network/API calls. This keeps uploads predictable and avoids one Groq request
per chunk.
"""

import re
from langchain_core.documents import Document

_HEADING_MAX = 110


def _location_label(metadata):
    if metadata.get("page_number") is not None:
        return f"page {metadata['page_number']}"
    if metadata.get("slide") is not None:
        return f"slide {metadata['slide']}"
    if metadata.get("sheet") is not None:
        return f"sheet {metadata['sheet']}"
    if metadata.get("image_number") is not None:
        return f"image {metadata['image_number']}"
    return "document"


def _find_heading(parent_text, chunk_text):
    """Pick a likely section heading preceding the chunk, if one is present."""
    text = (parent_text or "").replace("\r", "")
    chunk = (chunk_text or "").strip()
    if not text or not chunk:
        return ""
    position = text.find(chunk[:100])
    if position < 0:
        position = 0
    preceding = text[:position].splitlines()[-12:]
    for line in reversed(preceding):
        candidate = re.sub(r"\s+", " ", line).strip(" #\t:-")
        if not candidate or len(candidate) > _HEADING_MAX:
            continue
        words = candidate.split()
        if len(words) <= 12 and (candidate.isupper() or candidate.istitle()):
            return candidate
    # If the chunk begins with a short title-like line, use it.
    first = re.sub(r"\s+", " ", chunk.splitlines()[0]).strip(" #\t:-")
    if first and len(first) <= _HEADING_MAX and len(first.split()) <= 12:
        if first.isupper() or first.istitle():
            return first
    return ""


def _parent_for_chunk(chunk, source_documents):
    metadata = chunk.metadata or {}
    source = metadata.get("file_name") or metadata.get("source")
    location_keys = ("page_number", "page", "slide", "sheet", "image_number")
    for parent in source_documents:
        parent_meta = parent.metadata or {}
        parent_source = parent_meta.get("file_name") or parent_meta.get("source")
        if source and parent_source and str(source) != str(parent_source):
            continue
        if all(
            key not in metadata or metadata.get(key) is None
            or parent_meta.get(key) == metadata.get(key)
            for key in location_keys
        ):
            return parent
    return None


def contextualize_chunks(chunks, source_documents):
    """Prepend a concise source/location/heading context to each chunk."""
    enriched = []
    for chunk in chunks:
        metadata = dict(chunk.metadata or {})
        original_text = chunk.page_content.strip()
        if metadata.get("contextualized"):
            enriched.append(chunk)
            continue

        parent = _parent_for_chunk(chunk, source_documents)
        parent_text = parent.page_content if parent is not None else original_text
        filename = (metadata.get("file_name") or metadata.get("source")
                    or "Uploaded document")
        location = _location_label(metadata)
        heading = _find_heading(parent_text, original_text)

        context_parts = [f"Document: {filename}", f"Location: {location}"]
        if heading:
            context_parts.append(f"Section/topic: {heading}")
        context = ". ".join(context_parts) + "."

        metadata["contextualized"] = True
        metadata["context_generation"] = "local_metadata_heading"
        enriched.append(Document(
            page_content=f"Document context: {context}\n\n{original_text}",
            metadata=metadata,
        ))
    return enriched
