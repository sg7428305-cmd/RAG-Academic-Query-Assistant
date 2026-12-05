PHASE 2 – STEP 3: FAST CONTEXTUAL RETRIEVAL + VISION MODEL FIX

INSTALL
1. Back up your current project folder.
2. Replace app.py with this package's app.py.
3. Copy this package's src files into your existing src folder.
4. KEEP your existing src/reranker.py (it is still required).
5. Keep your existing .env and GROQ_API_KEY.
6. Run: streamlit run app.py

WHAT WAS FIXED
- Replaced the retired Groq vision model ID with qwen/qwen3.8-27b.
- Vision calls are disabled by default so regular uploads do not wait for
  image-analysis API calls. OCR and normal text extraction still work.
- Contextual enrichment is now local and fast: it adds document name,
  page/slide/sheet, and a detected section heading when available.
- It no longer makes a separate Groq request for every chunk.
- Existing FAISS index remains compatible and is not deleted or rebuilt.

OPTIONAL IMAGE / DIAGRAM UNDERSTANDING
To enable Groq vision, add these lines to the existing .env file:
ENABLE_VISION=true
GROQ_VISION_MODEL=qwen/qwen3.8-27b

Restart Streamlit after changing .env. Vision requests may increase upload
time, especially for PDFs containing many pages with images/drawings.

IMPORTANT
- Do not replace or delete your .env file. Never share your API key.
- Previously indexed documents remain searchable. Newly uploaded documents
  receive the updated local contextual prefix.
- To contextualize old documents, reprocess them using your project's safe
  index rebuild workflow; do not delete FAISS files without a backup.


TROUBLESHOOTING
A) If you see ModuleNotFoundError: No module named 'torchvision':
   Activate the same Python environment used to run Streamlit, then run:
       python -m pip install torchvision
   Then restart Streamlit. If pip reports a Torch/Torchvision version conflict,
   share the output of `python -m pip show torch torchvision` so compatible
   versions can be selected.

B) To avoid Groq 429 rate-limit errors during normal uploads, set this in
   the project-root .env file:
       ENABLE_VISION=false
   Save .env and restart Streamlit. Text extraction and OCR continue to work.

C) If you deliberately enable vision, use a low output limit (250 tokens)
   and note that Groq may still return HTTP 429 when the account's output-token
   quota is exhausted. The application now skips that optional description
   and continues indexing the document.

D) The Streamlit st.components.v1.html notice is a deprecation warning, not
   an upload failure. Mermaid diagram rendering still uses the HTML component
   in this version; it can be migrated separately without changing retrieval.
