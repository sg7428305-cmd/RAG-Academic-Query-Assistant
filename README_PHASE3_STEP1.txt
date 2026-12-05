# Phase 3 – Step 1: AI Document Summarization

## What's added
- Short summary
- Detailed summary
- Chapter-wise / section-wise summary
- Long-document map-reduce summarization
- Summaries are grounded only in the selected document's indexed chunks

## Installation
1. Stop Streamlit with Ctrl+C.
2. Back up your current `app.py` and `src` folder.
3. Extract this ZIP into your project folder and replace `app.py` and the supplied `src` files.
4. Keep your existing `.env` file and `data` folder. Do not overwrite or delete your saved FAISS index.
5. Ensure `.env` contains your existing `GROQ_API_KEY=...` setting.
6. Install any missing requirements if needed:
   `python -m pip install -r requirements.txt`
7. Start the app:
   `python -m streamlit run app.py`

## How to use
1. Upload and process a document as usual.
2. Scroll to **AI Document Summarization**.
3. Select the document and summary type.
4. Click **Generate Summary**.

## Notes
- This version uses the same Groq model configured in the existing question-answering module: `openai/gpt-oss-120b`.
- Vision can remain disabled (`ENABLE_VISION=false`); summarization uses extracted/indexed text.
- Long documents are split into text batches, summarized, then combined. Each batch requires a Groq request, so large documents can still encounter API rate limits.
- `.env`, API keys, saved indexes, and user documents are intentionally not included in this ZIP.
