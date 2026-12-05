PHASE 2 STEP 3 — PDF UPLOAD FIX

1. Stop Streamlit (Ctrl+C).
2. Extract this ZIP.
3. Replace app.py in your project root.
4. Replace src/document_loader.py in your src folder.
5. Keep all other existing project files, including src/reranker.py,
   src/hybrid_search.py, src/ask_question.py, your .env, and data folder.
6. In .env, set ENABLE_VISION=false while testing uploads.
7. Restart with: python -m streamlit run app.py

Changes:
- Replaced deprecated components.html with st.html for Mermaid rendering.
- OCR failure (e.g. missing Tesseract executable) no longer aborts extraction
  of selectable PDF text.
- Scanned-only PDFs show a clearer error if OCR cannot run.
- Groq vision remains optional and is not needed for normal text PDF upload.

Important: pytesseract is only a Python wrapper. Scanned PDF OCR also requires
the separate Tesseract OCR application installed on Windows.
