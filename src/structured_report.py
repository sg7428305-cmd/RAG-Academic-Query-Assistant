"""Convert extracted academic information into structured records and reports."""

import csv
import io
import re


def _clean(value):
    value = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", str(value or "")).strip()
    value = re.sub(r"\s+", " ", value)
    return value


def _category_from_heading(heading):
    text = heading.lower()
    if any(word in text for word in ("definition", "meaning", "terminology")):
        return "Definitions"
    if any(word in text for word in ("formula", "equation", "mathematical")):
        return "Formulas and equations"
    if any(word in text for word in ("date", "event", "timeline")):
        return "Dates and events"
    if any(word in text for word in ("concept", "key term", "topic")):
        return "Key concepts"
    if any(word in text for word in ("important", "key point", "fact", "conclusion")):
        return "Important points"
    return "Other information"


def parse_extraction_markdown(markdown_text):
    """Parse model Markdown into display rows; preserve original wording and citations."""
    rows = []
    current_category = "Extracted information"
    for raw_line in str(markdown_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        heading = re.match(r"^#{1,4}\s+(.+)$", line)
        if heading:
            current_category = _category_from_heading(heading.group(1))
            continue
        # Keep table rows as readable content; skip Markdown separator rows.
        if line.startswith("|") and re.fullmatch(r"[\s|:-]+", line):
            continue
        if line.startswith("|"):
            cells = [_clean(cell) for cell in line.strip("|").split("|")]
            item = " — ".join(cell for cell in cells if cell)
        else:
            item = _clean(line)
        item = item.strip("`")
        if item and item not in {"---", "***"}:
            rows.append({
                "category": current_category,
                "information": item,
            })
    return rows


def build_csv(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["Category", "Extracted information"])
    writer.writeheader()
    for row in rows:
        writer.writerow({
            "Category": row.get("category", ""),
            "Extracted information": row.get("information", ""),
        })
    return buffer.getvalue()


def build_markdown_report(filename, extraction_type, rows):
    sections = {}
    for row in rows:
        sections.setdefault(row.get("category", "Other information"), []).append(
            row.get("information", "")
        )
    parts = [
        f"# Structured Extraction Report: {filename}",
        f"**Extraction type:** {extraction_type}",
        "",
        "> Review extracted facts against the original document before relying on them.",
        "",
    ]
    for category, items in sections.items():
        parts.append(f"## {category}")
        parts.extend(f"- {item}" for item in items)
        parts.append("")
    if not sections:
        parts.append("No structured items could be parsed from the extraction output.")
    return "\n".join(parts)
