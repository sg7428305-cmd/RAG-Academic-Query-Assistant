"""Key information extraction from indexed document chunks."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

MODEL_NAME = "openai/gpt-oss-120b"
BATCH_CHARS = 8500


def _page_label(doc):
    metadata = doc.metadata or {}
    if metadata.get("page_number") is not None:
        return f"Page {metadata['page_number']}"
    if metadata.get("page") is not None:
        try:
            return f"Page {int(metadata['page']) + 1}"
        except (TypeError, ValueError):
            return f"Page {metadata['page']}"
    if metadata.get("slide") is not None:
        return f"Slide {metadata['slide']}"
    if metadata.get("sheet") is not None:
        return f"Sheet {metadata['sheet']}"
    return "Section"


def _ordered_documents(documents):
    def key(doc):
        metadata = doc.metadata or {}
        value = metadata.get("page_number", metadata.get("page", 0))
        try:
            value = int(value)
        except (TypeError, ValueError):
            value = 0
        return value
    return sorted(documents, key=key)


def _make_batches(documents):
    batches, current, length = [], [], 0
    for doc in _ordered_documents(documents):
        content = (doc.page_content or "").strip()
        if not content:
            continue
        piece = f"[{_page_label(doc)}]\n{content}"
        if current and length + len(piece) > BATCH_CHARS:
            batches.append("\n\n".join(current))
            current, length = [], 0
        current.append(piece)
        length += len(piece)
    if current:
        batches.append("\n\n".join(current))
    return batches


def _text(response):
    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = "\n".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content).strip()


def extract_key_information(filename, documents, extraction_type="All key information"):
    """Extract requested information from one document using map-reduce."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY was not found. Add it to the .env file in the project root."
        )
    if not documents:
        raise ValueError("No indexed text was found for this document.")

    batches = _make_batches(documents)
    if not batches:
        raise ValueError("The selected document contains no readable text.")

    llm = ChatGroq(
        model=MODEL_NAME,
        temperature=0,
        max_tokens=700,
        api_key=api_key,
    )

    focus = {
        "All key information": (
            "Extract all relevant categories: key concepts, definitions, "
            "important points, dates/events, names/organizations, and formulas "
            "or equations when present."
        ),
        "Key concepts": "Extract the key concepts and briefly explain each.",
        "Definitions": "Extract explicit definitions and the terms they define.",
        "Important points": "Extract the most important facts, arguments, steps, and conclusions.",
        "Dates and events": "Extract dates, time periods, and the events associated with them.",
        "Formulas and equations": "Extract formulas, equations, symbols, and any explanation given for them.",
    }
    if extraction_type not in focus:
        raise ValueError("Unknown extraction type selected.")

    map_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a careful academic information extractor. Use only the source "
         "text. Do not infer missing information or add outside knowledge. "
         "If a category is not present, write 'Not found in this section'. "
         "Preserve exact technical terms, numbers, units, and formula notation. "
         "Attach the provided page or slide label to each extracted item."),
        ("human",
         "Document: {filename}\nPart {part_number} of {part_total}\n"
         "Extraction focus: {focus}\n\n"
         "Source material:\n{source_text}\n\n"
         "Return concise, structured Markdown grouped by category. Keep each "
         "item traceable to its source page/slide label.")
    ])

    partial_results = []
    for number, batch in enumerate(batches, start=1):
        response = (map_prompt | llm).invoke({
            "filename": filename,
            "part_number": number,
            "part_total": len(batches),
            "focus": focus[extraction_type],
            "source_text": batch,
        })
        partial_results.append(
            f"### Extracted from part {number}\n{_text(response)}"
        )

    reduce_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You consolidate extracted academic information. Only use the supplied "
         "extraction notes. Preserve page references, numbers, units, and formulas. "
         "Remove duplicates without losing distinct details. Never invent missing "
         "information. Clearly state when a requested category was not found."),
        ("human",
         "Document: {filename}\nExtraction type: {extraction_type}\n\n"
         "Consolidate these notes into a clean Markdown result. Use suitable "
         "headings and tables where helpful. Keep source page/slide references "
         "beside each item.\n\n{notes}")
    ])
    final_response = (reduce_prompt | llm).invoke({
        "filename": filename,
        "extraction_type": extraction_type,
        "notes": "\n\n---\n\n".join(partial_results),
    })
    result = _text(final_response)
    if not result:
        raise RuntimeError("The language model returned an empty extraction.")
    return result
