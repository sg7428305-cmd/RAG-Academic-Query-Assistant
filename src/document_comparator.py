"""Compare multiple indexed academic documents using Groq."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

MODEL_NAME = "openai/gpt-oss-120b"
MAX_CHARS_PER_DOCUMENT = 6500


def _source_label(doc):
    metadata = doc.metadata or {}
    for key in ("page_number", "page", "slide", "sheet"):
        if metadata.get(key) is not None:
            value = metadata[key]
            if key == "page":
                try:
                    value = int(value) + 1
                except (TypeError, ValueError):
                    pass
                return f"Page {value}"
            return f"{key.title()} {value}"
    return "Section"


def _document_text(chunks):
    parts = []
    used = 0
    for chunk in chunks:
        content = (chunk.page_content or "").strip()
        if not content:
            continue
        piece = f"[{_source_label(chunk)}]\n{content}"
        remaining = MAX_CHARS_PER_DOCUMENT - used
        if remaining <= 0:
            break
        if len(piece) > remaining:
            piece = piece[:remaining]
        parts.append(piece)
        used += len(piece)
    return "\n\n".join(parts)


def compare_documents(documents_by_name, comparison_type="Comprehensive comparison"):
    """Compare at least two documents; documents_by_name maps filename to chunks."""
    if len(documents_by_name) < 2:
        raise ValueError("Select at least two different documents to compare.")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY was not found. Add it to the .env file in the project root."
        )

    prepared = []
    for filename, chunks in documents_by_name.items():
        text = _document_text(chunks)
        if not text:
            raise ValueError(f"No readable indexed text was found in {filename}.")
        prepared.append(f"## DOCUMENT: {filename}\n{text}")

    focus_options = {
        "Comprehensive comparison": (
            "Compare the main topics, key concepts, definitions, methods, "
            "examples, conclusions, similarities, differences, and unique "
            "contributions of each document."
        ),
        "Topic comparison": (
            "Compare the subjects, main topics, subtopics, and coverage. "
            "Identify topics shared by the documents and topics unique to each."
        ),
        "Concept and definition comparison": (
            "Compare important concepts and definitions. Identify matching, "
            "similar, differently explained, and unique concepts."
        ),
        "Methods and approach comparison": (
            "Compare methods, procedures, algorithms, workflows, and approaches "
            "described in the documents."
        ),
        "Exam preparation comparison": (
            "Compare important exam-relevant topics, definitions, formulas, "
            "steps, and areas that appear in more than one document. Do not "
            "predict exam questions."
        ),
    }
    if comparison_type not in focus_options:
        raise ValueError("Unknown comparison type selected.")

    llm = ChatGroq(
        model=MODEL_NAME,
        temperature=0,
        max_tokens=1200,
        api_key=api_key,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are an academic document comparison assistant. Use only the "
         "provided document extracts. Do not use outside knowledge or assume "
         "that a topic is absent from a document if the supplied extract may "
         "be incomplete. Clearly label uncertain or insufficient evidence. "
         "Do not invent page references. Attribute every document-specific "
         "claim to its filename and, where supplied, page/slide label. "
         "Distinguish exact matches from concepts that are merely related."),
        ("human",
         "Comparison type: {comparison_type}\n"
         "Task: {focus}\n\n"
         "Compare these documents. Return clear Markdown with these sections:\n"
         "1. Overview of each document\n"
         "2. Similarities\n"
         "3. Differences (use a table where useful)\n"
         "4. Topics or information unique to each document\n"
         "5. Important combined takeaways\n"
         "6. Evidence and source references\n\n"
         "Documents:\n{documents_text}")
    ])
    response = (prompt | llm).invoke({
        "comparison_type": comparison_type,
        "focus": focus_options[comparison_type],
        "documents_text": "\n\n---\n\n".join(prepared),
    })
    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = "\n".join(
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in content
        )
    result = str(content).strip()
    if not result:
        raise RuntimeError("The model returned an empty comparison.")
    return result
