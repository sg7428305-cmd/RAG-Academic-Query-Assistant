"""Source-grounded long-document summarization for Phase 3, Step 1."""

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

MODEL_NAME = "openai/gpt-oss-120b"
MAX_BATCH_CHARS = 10000


def _page_label(doc):
    metadata = doc.metadata or {}
    page = metadata.get("page_number")
    if page is None and metadata.get("page") is not None:
        try:
            page = int(metadata["page"]) + 1
        except (TypeError, ValueError):
            page = metadata.get("page")
    if page is not None:
        return f"Page {page}"
    if metadata.get("slide") is not None:
        return f"Slide {metadata['slide']}"
    if metadata.get("sheet") is not None:
        return f"Sheet {metadata['sheet']}"
    return "Document section"


def _ordered_chunks(documents):
    def sort_key(doc):
        metadata = doc.metadata or {}
        page = metadata.get("page_number", metadata.get("page", 0))
        try:
            page = int(page)
        except (TypeError, ValueError):
            page = 0
        start = metadata.get("start_index", 0)
        try:
            start = int(start)
        except (TypeError, ValueError):
            start = 0
        return page, start
    return sorted(documents, key=sort_key)


def _make_batches(documents, max_chars=MAX_BATCH_CHARS):
    batches, current, current_size = [], [], 0
    for doc in _ordered_chunks(documents):
        text = (doc.page_content or "").strip()
        if not text:
            continue
        label = _page_label(doc)
        piece = f"[{label}]\\n{text}"
        if current and current_size + len(piece) > max_chars:
            batches.append("\\n\\n".join(current))
            current, current_size = [], 0
        current.append(piece)
        current_size += len(piece)
    if current:
        batches.append("\\n\\n".join(current))
    return batches


def _response_text(response):
    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = "\\n".join(
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in content
        )
    return str(content).strip()


def summarize_document(filename, documents, summary_type):
    """Summarize indexed chunks from one document using map-reduce."""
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
        max_tokens=850,
        api_key=api_key,
    )

    if summary_type == "Short summary":
        target = (
            "Create a concise summary in about 150-250 words. Include the "
            "document's central topic, main ideas, and important conclusion."
        )
    elif summary_type == "Detailed summary":
        target = (
            "Create a detailed, well-organized summary. Explain the main "
            "concepts, definitions, processes, examples, and conclusions. "
            "Use headings and bullet points where useful."
        )
    elif summary_type == "Chapter-wise summary":
        target = (
            "Create a section-wise or chapter-wise summary. Preserve the "
            "section headings when they are present in the source. If formal "
            "chapter headings are unavailable, organize the summary by the "
            "page ranges or topics visible in the source. Do not invent chapters."
        )
    else:
        raise ValueError("Unknown summary type selected.")

    map_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You summarize academic source material faithfully. Use only the "
         "provided text. Do not add outside facts, invented examples, or "
         "unsupported headings. Preserve technical terms and important details."),
        ("human",
         "Document: {filename}\\nPart {part_number} of {part_total}\\n"
         "Task: Extract the important ideas from this part as structured "
         "notes that can be combined into a complete document summary. "
         "Retain definitions, formulas, named concepts, steps, and conclusions "
         "when present.\\n\\nSource text:\\n{source_text}")
    ])

    partials = []
    for index, batch in enumerate(batches, start=1):
        response = (map_prompt | llm).invoke({
            "filename": filename,
            "part_number": index,
            "part_total": len(batches),
            "source_text": batch,
        })
        partials.append(f"Part {index} notes:\\n{_response_text(response)}")

    reduce_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are an academic summarization assistant. The supplied notes "
         "come from one uploaded document. Use only those notes. Do not "
         "invent facts or fill gaps with outside knowledge. If information "
         "is unclear or absent, do not guess."),
        ("human",
         "Document: {filename}\\nSummary format: {summary_type}\\n"
         "Instructions: {target}\\n\\n"
         "Combine the following notes into one coherent summary. Remove "
         "repetition, retain important details, and do not claim that the "
         "summary covers content not represented in the notes.\\n\\n{notes}")
    ])
    final_response = (reduce_prompt | llm).invoke({
        "filename": filename,
        "summary_type": summary_type,
        "target": target,
        "notes": "\\n\\n---\\n\\n".join(partials),
    })
    result = _response_text(final_response)
    if not result:
        raise RuntimeError("The language model returned an empty summary.")
    return result
