from pathlib import Path
from io import BytesIO
import base64
import os

import pymupdf
import pdfplumber
import pytesseract
from PIL import Image
from dotenv import load_dotenv
from langchain_core.documents import Document

# Load .env BEFORE reading vision settings.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

MIN_TEXT_LENGTH = 40
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
ENABLE_VISION = os.getenv("ENABLE_VISION", "false").strip().lower() in {
    "1", "true", "yes", "on"
}


def _doc(text, path, **metadata):
    text = (text or "").strip()
    if not text:
        return None
    data = {"source": path.name, "file_name": path.name, **metadata}
    return Document(page_content=text, metadata=data)


def _image_to_png_bytes(image):
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def describe_image_with_vision(image_bytes, context=""):
    """Describe a diagram/image using Groq's vision-capable model.

    Returns an empty string if the API key, model, or vision request is
    unavailable. The caller still retains any text/OCR it extracted.
    """
    if not ENABLE_VISION:
        return ""

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("Vision description skipped: GROQ_API_KEY is missing.")
        return ""

    try:
        from langchain_groq import ChatGroq
        from langchain_core.messages import HumanMessage

        encoded = base64.b64encode(image_bytes).decode("utf-8")
        llm = ChatGroq(
            model=VISION_MODEL,
            temperature=0,
            # Keep output short to reduce Groq output-token consumption.
            max_tokens=250,
            api_key=api_key,
        )

        prompt = (
            "Analyze this image from an academic document. If it contains a "
            "diagram, flowchart, chart, graph, architecture, table, or other "
            "visual, describe it carefully. Include its title, all readable "
            "labels, shapes, components, arrows, direction of flow, and the "
            "relationships between components. Explain the sequence step by "
            "step where applicable. Preserve exact readable wording. Do not "
            "invent labels or relationships that are not visible. If it is "
            "not a diagram, summarize the relevant visual content."
        )
        if context:
            prompt += f"\nDocument context: {context}"

        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                },
            ]
        )
        response = llm.invoke([message])
        content = response.content
        if isinstance(content, list):
            content = "\n".join(
                item.get("text", str(item)) if isinstance(item, dict) else str(item)
                for item in content
            )
        return str(content).strip()

    except Exception as exc:
        # Vision is optional. In particular, a Groq 429 rate limit must not
        # stop document upload or text/OCR extraction.
        error_text = str(exc)
        if "429" in error_text or "rate_limit" in error_text.lower():
            print("Vision description skipped: Groq rate limit reached. "
                  "Text/OCR extraction will continue.")
        else:
            print(f"Vision description skipped: {type(exc).__name__}: {exc}")
        return ""


def _extract_image_text(image, path, **metadata):
    image_bytes = _image_to_png_bytes(image)

    try:
        ocr_text = pytesseract.image_to_string(image, lang="eng").strip()
    except Exception as exc:
        print(f"OCR skipped for {path.name}: {exc}")
        ocr_text = ""

    visual_description = describe_image_with_vision(image_bytes, path.name)
    parts = []
    if ocr_text:
        parts.append("Text detected in image:\n" + ocr_text)
    if visual_description:
        parts.append("Visual/diagram interpretation:\n" + visual_description)

    return _doc(
        "\n\n".join(parts),
        path,
        extraction_method="OCR + vision" if visual_description else "OCR",
        **metadata,
    )


def _safe_ocr(image, source_name, page_number=None):
    """Run OCR without allowing a missing Tesseract install to abort uploads."""
    try:
        return pytesseract.image_to_string(image, lang="eng").strip()
    except Exception as exc:
        where = f", page {page_number}" if page_number is not None else ""
        print(
            f"OCR unavailable for {source_name}{where}: {type(exc).__name__}: {exc}. "
            "Install the Tesseract OCR application to read scanned pages; "
            "selectable PDF text extraction will continue."
        )
        return ""


def load_pdf_documents(pdf_path):
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError("Expected a PDF file.")
    if path.stat().st_size == 0:
        raise ValueError("The PDF file is empty.")

    docs = []
    try:
        pdf = pymupdf.open(str(path))
    except Exception as exc:
        raise ValueError(
            "Could not open PDF. It may be damaged or encrypted."
        ) from exc

    try:
        if pdf.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")

        with pdfplumber.open(str(path)) as table_pdf:
            for i, page in enumerate(pdf):
                text = page.get_text("text").strip()
                method = "text"

                # OCR pages that contain little or no selectable text.
                if len(text) < MIN_TEXT_LENGTH:
                    pix = page.get_pixmap(
                        matrix=pymupdf.Matrix(2, 2), alpha=False
                    )
                    page_image = Image.open(BytesIO(pix.tobytes("png")))
                    ocr = _safe_ocr(page_image, path.name, i + 1)
                    if len(ocr) > len(text):
                        text, method = ocr, "OCR"

                # Extract tables when available.
                table_parts = []
                if i < len(table_pdf.pages):
                    try:
                        tables = table_pdf.pages[i].extract_tables() or []
                        for table_no, table in enumerate(tables, 1):
                            rows = [
                                " | ".join(str(cell or "").strip() for cell in row)
                                for row in table
                            ]
                            rows = [row for row in rows if row.strip(" |")]
                            if rows:
                                table_parts.append(
                                    f"Table {table_no}:\n" + "\n".join(rows)
                                )
                    except Exception as exc:
                        print(f"Table extraction skipped on PDF page {i + 1}: {exc}")

                if table_parts:
                    text += "\n\n" + "\n\n".join(table_parts)

                # IMPORTANT FIX:
                # Detect ANY embedded image OR ANY vector drawing. A threshold
                # such as len(get_drawings()) >= 5 can miss simple flowcharts.
                try:
                    has_images = bool(page.get_images(full=True))
                    has_vector_drawings = bool(page.get_drawings())
                    has_visuals = has_images or has_vector_drawings
                except Exception as exc:
                    print(f"Visual detection skipped on page {i + 1}: {exc}")
                    has_visuals = False

                if has_visuals:
                    try:
                        # Render the whole page so the model can see labels,
                        # arrows, connectors, and the relationships in context.
                        pix = page.get_pixmap(
                            matrix=pymupdf.Matrix(2, 2), alpha=False
                        )
                        page_image_bytes = pix.tobytes("png")
                        description = describe_image_with_vision(
                            page_image_bytes,
                            f"{path.name}, page {i + 1}",
                        )
                        if description:
                            text += (
                                "\n\nVisual/diagram interpretation:\n"
                                + description
                            )
                            method += " + vision"
                    except Exception as exc:
                        print(
                            f"Could not analyze visuals on PDF page {i + 1}: {exc}"
                        )

                item = _doc(
                    text,
                    path,
                    page=i,
                    page_number=i + 1,
                    extraction_method=method,
                    has_tables=bool(table_parts),
                )
                if item:
                    docs.append(item)
    finally:
        pdf.close()

    if not docs:
        raise ValueError(
            "No selectable text could be extracted from this PDF. It may be a "
            "scanned/image-only PDF. OCR could not extract text; install the "
            "Tesseract OCR application and try again, or upload a text-based PDF."
        )
    return docs


def load_documents(file_path):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError("The file is empty.")

    ext = path.suffix.lower()
    docs = []

    if ext == ".pdf":
        return load_pdf_documents(path)

    elif ext == ".docx":
        from docx import Document as DocxDocument

        doc = DocxDocument(str(path))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for n, table in enumerate(doc.tables, 1):
            rows = [
                " | ".join(cell.text.strip() for cell in row.cells)
                for row in table.rows
            ]
            parts.append(f"Table {n}:\n" + "\n".join(rows))

        item = _doc("\n\n".join(parts), path, extraction_method="python-docx")
        if item:
            docs.append(item)

        # Analyze embedded images in Word documents.
        for image_no, inline_shape in enumerate(doc.inline_shapes, 1):
            try:
                rel_id = (
                    inline_shape._inline.graphic.graphicData.pic
                    .blipFill.blip.embed
                )
                image_part = doc.part.related_parts[rel_id]
                image = Image.open(BytesIO(image_part.blob)).convert("RGB")
                visual_doc = _extract_image_text(
                    image,
                    path,
                    image_number=image_no,
                    content_type="embedded image",
                )
                if visual_doc:
                    docs.append(visual_doc)
            except Exception as exc:
                print(f"Could not process Word image {image_no}: {exc}")

    elif ext == ".pptx":
        from pptx import Presentation

        prs = Presentation(str(path))
        for slide_no, slide in enumerate(prs.slides, 1):
            parts = []
            image_no = 0

            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.text.strip():
                    parts.append(shape.text.strip())

                if getattr(shape, "has_table", False):
                    for row in shape.table.rows:
                        parts.append(
                            " | ".join(cell.text.strip() for cell in row.cells)
                        )

                # Picture shapes are passed to OCR and the vision model.
                if getattr(shape, "shape_type", None) == 13:
                    image_no += 1
                    try:
                        image = Image.open(
                            BytesIO(shape.image.blob)
                        ).convert("RGB")
                        visual_doc = _extract_image_text(
                            image,
                            path,
                            slide=slide_no,
                            image_number=image_no,
                            content_type="slide image",
                        )
                        if visual_doc:
                            docs.append(visual_doc)
                    except Exception as exc:
                        print(f"Could not process slide image: {exc}")

            # Also send a rendered slide to vision when it contains diagrams
            # made from editable PowerPoint shapes and connectors.
            # python-pptx has no built-in slide renderer; image-only extraction
            # above handles pictures, while shape text is preserved here.
            item = _doc(
                "\n".join(parts),
                path,
                slide=slide_no,
                extraction_method="python-pptx",
            )
            if item:
                docs.append(item)

    elif ext in {".xlsx", ".xls"}:
        import pandas as pd

        sheets = pd.read_excel(path, sheet_name=None, dtype=str)
        for sheet_name, frame in sheets.items():
            frame = frame.fillna("")
            text = (
                f"Sheet: {sheet_name}\n"
                f"Columns: {', '.join(map(str, frame.columns))}\n"
                + frame.to_csv(index=False)
            )
            item = _doc(
                text, path, sheet=sheet_name, extraction_method="pandas"
            )
            if item:
                docs.append(item)

    elif ext == ".csv":
        import pandas as pd

        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        item = _doc(frame.to_csv(index=False), path, extraction_method="pandas")
        if item:
            docs.append(item)

    elif ext == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace")
        item = _doc(text, path, extraction_method="text")
        if item:
            docs.append(item)

    elif ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        with Image.open(path) as image:
            image = image.convert("RGB")
            item = _extract_image_text(image, path)
        if item:
            docs.append(item)

    else:
        raise ValueError(f"Unsupported file type: {ext}")

    if not docs:
        raise ValueError("No readable text found in this file.")
    return docs
