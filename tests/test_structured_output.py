import unittest
from src.structured_report import (
    parse_extraction_markdown,
    build_csv,
    build_markdown_report,
)


class StructuredOutputTests(unittest.TestCase):
    def test_parser_groups_definitions_and_formulas(self):
        markdown = (
            "## Definitions\n"
            "- RAG: Retrieval-Augmented Generation. (Page 2)\n"
            "## Formulas and equations\n"
            "- Accuracy = correct predictions / total predictions. (Page 5)\n"
        )
        rows = parse_extraction_markdown(markdown)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["category"], "Definitions")
        self.assertIn("Page 2", rows[0]["information"])
        self.assertEqual(rows[1]["category"], "Formulas and equations")

    def test_csv_contains_headers_and_rows(self):
        rows = [
            {"category": "Definitions", "information": "RAG means Retrieval-Augmented Generation."}
        ]
        csv_text = build_csv(rows)
        self.assertIn("Category,Extracted information", csv_text)
        self.assertIn("Definitions", csv_text)

    def test_markdown_report_contains_filename_and_items(self):
        rows = [
            {"category": "Key concepts", "information": "FAISS performs vector similarity search."}
        ]
        report = build_markdown_report("Deep Learning.pdf", "Key concepts", rows)
        self.assertIn("Deep Learning.pdf", report)
        self.assertIn("Key concepts", report)
        self.assertIn("FAISS", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
