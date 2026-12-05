# Phase 3 – Step 2: Key Information Extraction

## What's added
- Extract key concepts, definitions, important points, dates/events, and formulas/equations.
- Extract all categories together.
- Preserve page/slide references when metadata is available.
- Download the extracted result as a Markdown file.

## Installation
1. Stop Streamlit with Ctrl+C.
2. Back up your current app.py and src folder.
3. Extract this ZIP into your project folder and replace app.py and the supplied src files.
4. Keep your existing .env file and data folder. Do not delete the saved FAISS index.
5. Ensure .env contains GROQ_API_KEY=... (keep it private).
6. Install missing requirements: python -m pip install -r requirements.txt
7. Run: python -m streamlit run app.py

## Use
Upload/process a document, scroll to Key Information Extraction, select a document and category, then click Extract Information.

## Notes
Uses the same Groq model as Phase 3 Step 1: openai/gpt-oss-120b. Long documents are processed in batches and may consume multiple API requests. Vision can remain disabled. Always verify important extracted information against the source document.
