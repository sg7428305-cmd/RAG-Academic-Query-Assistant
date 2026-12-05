import json
import hashlib
import uuid
import sqlite3
import secrets
import hmac
import re
import html
from datetime import datetime
from pathlib import Path

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ask_question import answer_question
from src.document_loader import load_documents
from src.contextual_retrieval import contextualize_chunks
from src.document_summarizer import summarize_document
from src.information_extractor import extract_key_information
from src.structured_report import parse_extraction_markdown, build_csv, build_markdown_report
from src.document_comparator import compare_documents
from src.excel_analytics import load_tabular_file, analyze_dataframe, build_analytics_markdown
from src.voice_multilingual import transcribe_audio, text_to_speech, translate_question_to_english
from src.security_utils import validate_upload, MAX_UPLOAD_BYTES

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "documents" / "uploads"
VECTORSTORE_DIR = BASE_DIR / "data" / "vectorstore" / "uploaded_index"
DOCUMENTS_INFO = BASE_DIR / "data" / "vectorstore" / "uploaded_documents.json"
CHAT_HISTORY_FILE = BASE_DIR / "data" / "vectorstore" / "chat_sessions.json"

SUPPORTED_TYPES = [
    "pdf", "docx", "pptx", "xlsx", "xls", "csv", "txt",
    "png", "jpg", "jpeg", "tif", "tiff", "bmp",
]
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.parent.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="RAG-Based Academic Query Assistant",
    page_icon="📚",
    layout="wide",
)


# -------------------- Phase 6: Authentication and User Workspaces --------------------
AUTH_DB = BASE_DIR / "data" / "accounts.sqlite3"
WORKSPACES_DIR = BASE_DIR / "data" / "workspaces"


def _get_auth_connection():
    AUTH_DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(AUTH_DB)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE COLLATE NOCASE,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_salt BLOB NOT NULL,
            password_hash BLOB NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    connection.commit()
    return connection


def _hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    digest = __import__("hashlib").pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, 310000
    )
    return salt, digest


def register_user(username, email, password):
    username = username.strip()
    email = email.strip().lower()
    if len(username) < 3:
        return False, "Username must contain at least 3 characters."
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return False, "Enter a valid email address."
    if len(password) < 8:
        return False, "Password must contain at least 8 characters."
    salt, password_hash = _hash_password(password)
    try:
        with _get_auth_connection() as connection:
            connection.execute(
                "INSERT INTO users(username,email,password_salt,password_hash,created_at) "
                "VALUES(?,?,?,?,?)",
                (username, email, salt, password_hash,
                 datetime.now().isoformat(timespec="seconds")),
            )
        return True, "Account created. You can now sign in."
    except sqlite3.IntegrityError:
        return False, "That username or email is already registered."


def authenticate_user(identifier, password):
    with _get_auth_connection() as connection:
        row = connection.execute(
            "SELECT id,username,email,password_salt,password_hash "
            "FROM users WHERE username=? COLLATE NOCASE OR email=? COLLATE NOCASE",
            (identifier.strip(), identifier.strip()),
        ).fetchone()
    if not row:
        return None
    salt, expected = row[3], row[4]
    _, actual = _hash_password(password, salt)
    if hmac.compare_digest(actual, expected):
        return {"id": row[0], "username": row[1], "email": row[2]}
    return None


if "authenticated_user" not in st.session_state:
    st.session_state.authenticated_user = None

if st.session_state.authenticated_user is None:
    st.title("📚 Academic Query Assistant")
    st.subheader("Sign in or create an account")
    login_tab, register_tab = st.tabs(["Sign in", "Create account"])

    with login_tab:
        with st.form("phase6_login_form"):
            login_identifier = st.text_input("Username or email")
            login_password = st.text_input("Password", type="password")
            login_submit = st.form_submit_button("Sign in", use_container_width=True)
        if login_submit:
            user = authenticate_user(login_identifier, login_password)
            if user:
                st.session_state.authenticated_user = user
                st.rerun()
            else:
                st.error("Incorrect username/email or password.")

    with register_tab:
        with st.form("phase6_register_form"):
            new_username = st.text_input("Choose a username")
            new_email = st.text_input("Email address")
            new_password = st.text_input("Create password", type="password")
            confirm_password = st.text_input("Confirm password", type="password")
            register_submit = st.form_submit_button(
                "Create account", use_container_width=True
            )
        if register_submit:
            if new_password != confirm_password:
                st.error("The passwords do not match.")
            else:
                success, message = register_user(
                    new_username, new_email, new_password
                )
                if success:
                    st.success(message)
                else:
                    st.error(message)

    st.info("Your account keeps its documents, chat history and index in a separate local workspace.")
    st.stop()

CURRENT_USER = st.session_state.authenticated_user

# Streamlit keeps session_state alive when a user logs out and another account
# signs in from the same browser session. Clear every user-owned in-memory value
# whenever the authenticated account changes, otherwise the next account could
# temporarily see the previous account's documents, chats, or analysis results.
_USER_SCOPED_SESSION_KEYS = (
    "uploaded_vector_store",
    "document_info",
    "chat_sessions",
    "active_chat_id",
    "chat_history",
    "pending_question",
    "generated_document_summary",
    "extracted_document_information",
    "phase4_comparison_result",
    "phase5_analytics_result",
    "selected_chat_id",
    "main_question_input",
    "phase7_voice_recording",
    "phase7_answer_language",
    "phase7_speak_answers",
)
_previous_workspace_user_id = st.session_state.get("workspace_user_id")
if _previous_workspace_user_id != CURRENT_USER["id"]:
    for _key in _USER_SCOPED_SESSION_KEYS:
        st.session_state.pop(_key, None)
    st.session_state["workspace_user_id"] = CURRENT_USER["id"]

USER_DATA_DIR = WORKSPACES_DIR / f"user_{CURRENT_USER['id']}"
UPLOAD_DIR = USER_DATA_DIR / "documents" / "uploads"
VECTORSTORE_DIR = USER_DATA_DIR / "vectorstore" / "uploaded_index"
DOCUMENTS_INFO = USER_DATA_DIR / "vectorstore" / "uploaded_documents.json"
CHAT_HISTORY_FILE = USER_DATA_DIR / "vectorstore" / "chat_sessions.json"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.parent.mkdir(parents=True, exist_ok=True)



@st.cache_resource
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def load_json(path):
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temp.replace(path)


def load_saved_uploaded_store():
    if not (VECTORSTORE_DIR / "index.faiss").exists() or not (
        VECTORSTORE_DIR / "index.pkl"
    ).exists():
        return None
    try:
        return FAISS.load_local(
            str(VECTORSTORE_DIR),
            get_embeddings(),
            allow_dangerous_deserialization=True,
        )
    except Exception as error:
        st.warning(f"Saved index could not be loaded: {error}")
        return None


def save_uploaded_store(store):
    store.save_local(str(VECTORSTORE_DIR))


def calculate_file_hash(data):
    return hashlib.sha256(data).hexdigest()


def create_chat():
    cid = str(uuid.uuid4())
    return cid, {
        "title": "New conversation",
        "messages": [],
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def render_answer(answer):
    """Render normal Markdown and turn Mermaid fenced blocks into diagrams."""
    answer = str(answer or "")
    pattern = re.compile(r"```mermaid\s*(.*?)```", re.IGNORECASE | re.DOTALL)
    diagrams = pattern.findall(answer)
    text_answer = pattern.sub("", answer).strip()

    if text_answer:
        st.markdown(text_answer)

    for diagram in diagrams:
        mermaid_code = diagram.strip()
        # Escape content before inserting it into the HTML component.
        safe_code = html.escape(mermaid_code)
        html_content = f"""
        <div class="mermaid">
        {safe_code}
        </div>
        <script type="module">
          import mermaid from
            'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
          mermaid.initialize({{
            startOnLoad: true,
            securityLevel: 'strict',
            theme: 'default',
            flowchart: {{ useMaxWidth: true, htmlLabels: true }}
          }});
        </script>
        """
        st.html(
    html_content,
    unsafe_allow_javascript=True,
)
        with st.expander("View Mermaid diagram code"):
            st.code(mermaid_code, language="mermaid")


if "uploaded_vector_store" not in st.session_state:
    st.session_state.uploaded_vector_store = load_saved_uploaded_store()
if "document_info" not in st.session_state:
    st.session_state.document_info = load_json(DOCUMENTS_INFO)
if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = load_json(CHAT_HISTORY_FILE)
if not st.session_state.chat_sessions:
    cid, chat = create_chat()
    st.session_state.chat_sessions[cid] = chat
    st.session_state.active_chat_id = cid
    save_json(CHAT_HISTORY_FILE, st.session_state.chat_sessions)
if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = next(iter(st.session_state.chat_sessions))
if st.session_state.active_chat_id not in st.session_state.chat_sessions:
    st.session_state.active_chat_id = next(iter(st.session_state.chat_sessions))
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

st.session_state.chat_history = st.session_state.chat_sessions[
    st.session_state.active_chat_id
]["messages"]

with st.sidebar:
    st.title("📚 Academic Query Assistant")
    st.caption(f"Signed in as: {CURRENT_USER['username']}")
    if st.button("🚪 Log out", use_container_width=True, key="phase6_logout"):
        # Remove account-specific data from this browser session before showing
        # the sign-in screen. Disk data remains safely inside that user's folder.
        for _key in _USER_SCOPED_SESSION_KEYS:
            st.session_state.pop(_key, None)
        st.session_state.pop("workspace_user_id", None)
        st.session_state.authenticated_user = None
        st.rerun()
    st.divider()
    st.caption("RAG-powered document assistant with diagram understanding")
    st.divider()
    st.subheader("💬 Chat History")

    if st.button("➕ New Chat", use_container_width=True):
        cid, chat = create_chat()
        st.session_state.chat_sessions[cid] = chat
        st.session_state.active_chat_id = cid
        save_json(CHAT_HISTORY_FILE, st.session_state.chat_sessions)
        st.rerun()

    chat_ids = list(st.session_state.chat_sessions)
    selected = st.selectbox(
        "Open a conversation",
        chat_ids,
        index=chat_ids.index(st.session_state.active_chat_id),
        format_func=lambda cid: st.session_state.chat_sessions[cid].get(
            "title", "Untitled"
        ),
        key="selected_chat_id",
    )
    if selected != st.session_state.active_chat_id:
        st.session_state.active_chat_id = selected
        st.rerun()

    if st.button("🗑️ Delete Current Chat", use_container_width=True):
        del st.session_state.chat_sessions[st.session_state.active_chat_id]
        if not st.session_state.chat_sessions:
            cid, chat = create_chat()
            st.session_state.chat_sessions[cid] = chat
        st.session_state.active_chat_id = next(iter(st.session_state.chat_sessions))
        save_json(CHAT_HISTORY_FILE, st.session_state.chat_sessions)
        st.rerun()

    st.divider()
    st.subheader("📂 Knowledge Base")
    st.metric("Indexed documents", len(st.session_state.document_info))
    if st.session_state.document_info:
        with st.expander("View indexed documents"):
            for filename in sorted(st.session_state.document_info):
                st.write(f"📄 {filename}")
    st.caption("Your documents and conversations are stored in your separate local workspace.")

st.title("RAG-Based Academic Query Assistant")
st.write(
    "Upload your study material, ask questions, understand diagrams, "
    "and generate flowcharts."
)
st.caption(
    "Fast upload mode is enabled. Text extraction and OCR run normally; "
    "optional Groq image/diagram descriptions can be enabled with "
    "ENABLE_VISION=true in your .env file."
)
st.info(
    "Tip: Ask **Draw a flowchart of RAG** to generate a diagram, or ask "
    "**Explain the diagram on page 3** after uploading a document."
)
st.divider()

with st.expander("🔐 System health and security checks"):
    key_ready = bool(__import__("os").getenv("GROQ_API_KEY"))
    st.write(f"Groq API key configured: {'Yes' if key_ready else 'No'}")
    st.write(f"User workspace exists: {'Yes' if USER_DATA_DIR.exists() else 'No'}")
    st.write(f"FAISS index available: {'Yes' if (VECTORSTORE_DIR / 'index.faiss').exists() else 'Not created yet'}")
    st.write("Upload limit: 50 MB per file")
    st.caption(
        "This is a local/student deployment setup. Do not expose the SQLite "
        "database, workspace folder, .env file, or FAISS index files publicly."
    )

st.subheader("📂 Add Documents")
uploaded_files = st.file_uploader(
    "Upload one or more documents",
    type=SUPPORTED_TYPES,
    accept_multiple_files=True,
    max_upload_size=50,
    help=(
        "Supported: PDF, DOCX, PPTX, XLSX, XLS, CSV, TXT, "
        "PNG, JPG, TIFF, BMP. Maximum size: 50 MB per file."
    ),
)

if st.button("⚙️ Process Documents", type="primary", use_container_width=True):
    if not uploaded_files:
        st.warning("Please select at least one document.")
    else:
        current_store = st.session_state.uploaded_vector_store
        current_info = dict(st.session_state.document_info)
        new_info, all_chunks, errors, skipped = {}, [], [], []
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=120,
            add_start_index=True,
        )
        progress = st.progress(0)
        status = st.empty()

        for index, uploaded_file in enumerate(uploaded_files):
            data = uploaded_file.getvalue()
            try:
                filename = validate_upload(uploaded_file.name, len(data))
            except ValueError as validation_error:
                errors.append(f"{uploaded_file.name}: {validation_error}")
                progress.progress((index + 1) / len(uploaded_files))
                continue
            digest = calculate_file_hash(data)
            status.write(f"Processing: {filename}")

            known_hashes = {
                value.get("sha256") for value in current_info.values()
            }
            known_hashes.update(
                value.get("sha256") for value in new_info.values()
            )
            if digest in known_hashes:
                skipped.append(filename)
                progress.progress((index + 1) / len(uploaded_files))
                continue

            try:
                safe_stem = Path(filename).stem
                disk_path = UPLOAD_DIR / (
                    f"{safe_stem}_{digest[:10]}"
                    f"{Path(filename).suffix.lower()}"
                )
                disk_path.write_bytes(data)

                documents = load_documents(str(disk_path))
                for document in documents:
                    document.metadata["file_name"] = filename
                    document.metadata["source"] = filename
                    document.metadata["sha256"] = digest

                chunks = splitter.split_documents(documents)
                if chunks:
                    # Add document-aware context before creating embeddings.
                    chunks = contextualize_chunks(chunks, documents)
                if not chunks:
                    raise ValueError("No text or visual-description chunks were created.")
                all_chunks.extend(chunks)

                info_key = filename
                if info_key in current_info or info_key in new_info:
                    info_key = (
                        f"{Path(filename).stem}_{digest[:8]}"
                        f"{Path(filename).suffix}"
                    )
                new_info[info_key] = {
                    "sha256": digest,
                    "chunks": len(chunks),
                    "uploaded_at": datetime.now().isoformat(timespec="seconds"),
                    "file_type": Path(filename).suffix.lower().lstrip("."),
                }
            except Exception as error:
                errors.append(f"{filename}: {error}")

            progress.progress((index + 1) / len(uploaded_files))

        if all_chunks:
            try:
                if current_store is None:
                    current_store = FAISS.from_documents(
                        all_chunks, get_embeddings()
                    )
                else:
                    current_store.add_documents(all_chunks)

                save_uploaded_store(current_store)
                current_info.update(new_info)
                save_json(DOCUMENTS_INFO, current_info)
                st.session_state.uploaded_vector_store = current_store
                st.session_state.document_info = current_info
                st.success(
                    f"Indexed {len(new_info)} new document(s). "
                    f"Total: {len(current_info)}."
                )
            except Exception as error:
                st.error(f"Could not save document index: {error}")
                st.exception(error)
        elif skipped and not errors:
            st.info("Selected documents were already indexed.")

        for name in skipped:
            st.caption(f"Skipped duplicate: {name}")
        for message in errors:
            st.error(message)

        progress.empty()
        status.empty()
        if all_chunks:
            st.rerun()

vector_store = st.session_state.uploaded_vector_store
if vector_store is not None:
    st.success(
        f"Knowledge base ready — "
        f"{len(st.session_state.document_info)} document(s) indexed."
    )
else:
    st.info("Upload and process a document to start asking questions.")

# -------------------- Phase 3: AI Document Summarization --------------------
if vector_store is not None:
    st.divider()
    st.subheader("📝 AI Document Summarization")
    st.write(
        "Generate a source-grounded summary of any document in your knowledge base."
    )

    indexed_docs = []
    docstore = getattr(vector_store, "docstore", None)
    stored_docs = getattr(docstore, "_dict", {})
    for stored_doc in stored_docs.values():
        metadata = getattr(stored_doc, "metadata", {}) or {}
        filename = metadata.get("file_name") or metadata.get("source")
        if filename:
            indexed_docs.append((str(filename), stored_doc))

    available_documents = sorted({name for name, _ in indexed_docs})
    if available_documents:
        summary_col1, summary_col2 = st.columns([2, 1])
        with summary_col1:
            selected_summary_document = st.selectbox(
                "Choose a document",
                available_documents,
                key="summary_document_choice",
            )
        with summary_col2:
            summary_type = st.selectbox(
                "Summary type",
                ["Short summary", "Detailed summary", "Chapter-wise summary"],
                key="summary_type_choice",
            )

        if st.button(
            "✨ Generate Summary",
            type="primary",
            use_container_width=True,
            key="generate_document_summary",
        ):
            selected_chunks = [
                doc for name, doc in indexed_docs
                if name == selected_summary_document
            ]
            with st.spinner("Reading document chunks and generating the summary..."):
                try:
                    generated_summary = summarize_document(
                        selected_summary_document,
                        selected_chunks,
                        summary_type,
                    )
                    st.session_state["generated_document_summary"] = {
                        "filename": selected_summary_document,
                        "summary_type": summary_type,
                        "content": generated_summary,
                    }
                except Exception as error:
                    st.error(f"Could not generate summary: {error}")
                    st.exception(error)

        saved_summary = st.session_state.get("generated_document_summary")
        if saved_summary and saved_summary.get("filename") == selected_summary_document:
            st.markdown("---")
            st.markdown(f"### {saved_summary.get('summary_type', 'Document summary')}")
            st.markdown(saved_summary.get("content", ""))
            st.caption(f"Source document: {selected_summary_document}")
    else:
        st.info("No indexed document chunks are available for summarization.")

# -------------------- Phase 3: Key Information Extraction --------------------
if vector_store is not None:
    st.divider()
    st.subheader("🔎 Key Information Extraction")
    st.write(
        "Extract important academic information from an indexed document "
        "and keep the page or slide references."
    )

    extraction_docs = []
    extraction_docstore = getattr(vector_store, "docstore", None)
    extraction_stored = getattr(extraction_docstore, "_dict", {})
    for stored_doc in extraction_stored.values():
        metadata = getattr(stored_doc, "metadata", {}) or {}
        document_name = metadata.get("file_name") or metadata.get("source")
        if document_name:
            extraction_docs.append((str(document_name), stored_doc))

    extraction_names = sorted({name for name, _ in extraction_docs})
    if extraction_names:
        extract_col1, extract_col2 = st.columns([2, 1])
        with extract_col1:
            selected_extraction_document = st.selectbox(
                "Choose a document for extraction",
                extraction_names,
                key="information_extraction_document",
            )
        with extract_col2:
            extraction_type = st.selectbox(
                "What should be extracted?",
                [
                    "All key information",
                    "Key concepts",
                    "Definitions",
                    "Important points",
                    "Dates and events",
                    "Formulas and equations",
                ],
                key="information_extraction_type",
            )

        if st.button(
            "🔍 Extract Information",
            type="primary",
            use_container_width=True,
            key="extract_document_information",
        ):
            selected_extraction_chunks = [
                doc for name, doc in extraction_docs
                if name == selected_extraction_document
            ]
            with st.spinner("Analyzing document and extracting information..."):
                try:
                    extracted_information = extract_key_information(
                        selected_extraction_document,
                        selected_extraction_chunks,
                        extraction_type,
                    )
                    st.session_state["extracted_document_information"] = {
                        "filename": selected_extraction_document,
                        "extraction_type": extraction_type,
                        "content": extracted_information,
                    }
                except Exception as error:
                    message = str(error)
                    if "429" in message or "rate_limit" in message.lower():
                        st.warning(
                            "Groq API rate limit reached. Please wait before "
                            "trying the extraction again."
                        )
                    else:
                        st.error(f"Could not extract information: {message}")

        saved_extraction = st.session_state.get("extracted_document_information")
        if (
            saved_extraction
            and saved_extraction.get("filename") == selected_extraction_document
            and saved_extraction.get("extraction_type") == extraction_type
        ):
            st.markdown("---")
            st.markdown("### Structured Extraction Results")
            st.caption(f"Source document: {selected_extraction_document}")

            structured_rows = parse_extraction_markdown(
                saved_extraction.get("content", "")
            )
            if structured_rows:
                grouped_rows = {}
                for result_row in structured_rows:
                    grouped_rows.setdefault(result_row["category"], []).append(
                        result_row["information"]
                    )

                st.metric("Information items extracted", len(structured_rows))
                for category_name, category_items in grouped_rows.items():
                    with st.expander(
                        f"{category_name} ({len(category_items)})",
                        expanded=True,
                    ):
                        for item_number, item_text in enumerate(category_items, start=1):
                            st.markdown(f"{item_number}. {item_text}")

                st.markdown("#### Tabular view")
                st.dataframe(
                    [
                        {
                            "Category": row["category"],
                            "Extracted information": row["information"],
                        }
                        for row in structured_rows
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

                csv_report = build_csv(structured_rows)
                markdown_report = build_markdown_report(
                    selected_extraction_document,
                    extraction_type,
                    structured_rows,
                )
                download_col1, download_col2 = st.columns(2)
                with download_col1:
                    st.download_button(
                        "⬇️ Download CSV",
                        data=csv_report,
                        file_name=f"{Path(selected_extraction_document).stem}_extraction.csv",
                        mime="text/csv",
                        key="download_extraction_csv",
                    )
                with download_col2:
                    st.download_button(
                        "⬇️ Download Markdown report",
                        data=markdown_report,
                        file_name=f"{Path(selected_extraction_document).stem}_extraction.md",
                        mime="text/markdown",
                        key="download_extraction_markdown",
                    )
            else:
                st.info(
                    "The model returned text, but no separate list items or table rows "
                    "could be identified. The original extraction is shown below."
                )
                st.markdown(saved_extraction.get("content", ""))
    else:
        st.info("No indexed document chunks are available for extraction.")


# -------------------- Phase 5: Excel and CSV Analytics --------------------
st.divider()
st.subheader("📈 Excel Analytics and Report Generator")
st.write(
    "Analyze uploaded Excel or CSV files with dataset summaries, missing-value "
    "checks, duplicate detection, charts, correlations, and downloadable reports."
)

tabular_documents = []
for document_key, document_details in st.session_state.document_info.items():
    file_type = str(document_details.get("file_type", "")).lower()
    if file_type in {"xlsx", "xls", "csv"}:
        digest = document_details.get("sha256", "")
        original_name = Path(document_key).name
        saved_path = UPLOAD_DIR / (
            f"{Path(original_name).stem}_{digest[:10]}.{file_type}"
        )
        if saved_path.exists():
            tabular_documents.append((document_key, saved_path))

if tabular_documents:
    tabular_names = [name for name, _ in tabular_documents]
    selected_table_name = st.selectbox(
        "Select an Excel or CSV file",
        tabular_names,
        key="phase5_tabular_file",
    )
    selected_table_path = dict(tabular_documents)[selected_table_name]

    try:
        workbook_sheets = load_tabular_file(selected_table_path)
        sheet_names = list(workbook_sheets.keys())
        selected_sheet = st.selectbox(
            "Select worksheet",
            sheet_names,
            key="phase5_sheet",
        )
        selected_frame = workbook_sheets[selected_sheet]

        if selected_frame.empty:
            st.warning("The selected sheet has no data rows.")
        else:
            st.markdown("#### Data preview")
            st.dataframe(
                selected_frame.head(20),
                use_container_width=True,
                hide_index=True,
            )

            if st.button(
                "📊 Analyze Spreadsheet",
                type="primary",
                use_container_width=True,
                key="phase5_analyze",
            ):
                try:
                    phase5_summary = analyze_dataframe(selected_frame)
                    phase5_report = build_analytics_markdown(
                        selected_table_name,
                        selected_sheet,
                        phase5_summary,
                    )
                    st.session_state["phase5_analytics_result"] = {
                        "filename": selected_table_name,
                        "sheet": selected_sheet,
                        "summary": phase5_summary,
                        "report": phase5_report,
                    }
                except Exception as error:
                    st.error(f"Could not analyze spreadsheet: {error}")

            saved_analytics = st.session_state.get("phase5_analytics_result")
            if (
                saved_analytics
                and saved_analytics.get("filename") == selected_table_name
                and saved_analytics.get("sheet") == selected_sheet
            ):
                result = saved_analytics["summary"]
                st.markdown("---")
                st.markdown("### Analysis Results")
                metric_cols = st.columns(4)
                metric_cols[0].metric("Rows", result["rows"])
                metric_cols[1].metric("Columns", result["columns"])
                metric_cols[2].metric("Missing cells", result["missing_cells"])
                metric_cols[3].metric("Duplicate rows", result["duplicate_rows"])

                if result["numeric_summary"]:
                    st.markdown("#### Numeric column statistics")
                    numeric_stats = selected_frame.select_dtypes(include="number").describe().T
                    st.dataframe(numeric_stats.round(3), use_container_width=True)

                    numeric_columns = list(selected_frame.select_dtypes(include="number").columns)
                    if numeric_columns:
                        chart_column = st.selectbox(
                            "Choose a numeric column for a distribution chart",
                            numeric_columns,
                            key="phase5_chart_column",
                        )
                        chart_data = selected_frame[chart_column].dropna()
                        if not chart_data.empty:
                            st.markdown(f"#### Distribution: {chart_column}")
                            st.bar_chart(chart_data.value_counts().sort_index())

                if result["category_summaries"]:
                    st.markdown("#### Categorical insights")
                    for column_name, counts in result["category_summaries"].items():
                        with st.expander(f"{column_name} — most frequent values"):
                            st.bar_chart(counts)

                if result["correlation"] is not None:
                    st.markdown("#### Correlation matrix")
                    st.dataframe(result["correlation"], use_container_width=True)

                st.markdown("#### Data quality: missing values")
                missing_frame = (
                    selected_frame.isna().sum()
                    .rename("Missing values")
                    .to_frame()
                )
                st.dataframe(missing_frame, use_container_width=True)

                st.download_button(
                    "⬇️ Download analytics report",
                    data=saved_analytics["report"],
                    file_name=f"{Path(selected_table_name).stem}_{selected_sheet}_analytics.md",
                    mime="text/markdown",
                    key="phase5_download_report",
                )
    except Exception as error:
        st.error(f"Could not open the selected spreadsheet: {error}")
else:
    st.info(
        "Upload and process an XLSX, XLS, or CSV file first. "
        "The original uploaded file must still exist in the project's data/documents/uploads folder."
    )


# -------------------- Phase 4: Multi-Document Comparison --------------------
if vector_store is not None:
    st.divider()
    st.subheader("📊 Multi-Document Comparison")
    st.write(
        "Compare two or more indexed academic documents to identify shared "
        "topics, differences, and information unique to each document."
    )

    comparison_chunks_by_name = {}
    comparison_docstore = getattr(vector_store, "docstore", None)
    comparison_stored_docs = getattr(comparison_docstore, "_dict", {})
    for comparison_doc in comparison_stored_docs.values():
        comparison_metadata = getattr(comparison_doc, "metadata", {}) or {}
        comparison_filename = (
            comparison_metadata.get("file_name")
            or comparison_metadata.get("source")
        )
        if comparison_filename:
            comparison_chunks_by_name.setdefault(
                str(comparison_filename), []
            ).append(comparison_doc)

    comparison_names = sorted(comparison_chunks_by_name)
    if len(comparison_names) >= 2:
        selected_comparison_documents = st.multiselect(
            "Select at least two documents",
            comparison_names,
            default=comparison_names[:2],
            max_selections=4,
            key="phase4_selected_documents",
        )
        comparison_type = st.selectbox(
            "Comparison focus",
            [
                "Comprehensive comparison",
                "Topic comparison",
                "Concept and definition comparison",
                "Methods and approach comparison",
                "Exam preparation comparison",
            ],
            key="phase4_comparison_type",
        )

        if st.button(
            "⚖️ Compare Documents",
            type="primary",
            use_container_width=True,
            key="phase4_compare_button",
        ):
            if len(selected_comparison_documents) < 2:
                st.warning("Please select at least two documents.")
            else:
                selected_comparison_data = {
                    name: comparison_chunks_by_name[name]
                    for name in selected_comparison_documents
                }
                with st.spinner(
                    "Comparing document content. This may take a little time..."
                ):
                    try:
                        comparison_result = compare_documents(
                            selected_comparison_data,
                            comparison_type,
                        )
                        st.session_state["phase4_comparison_result"] = {
                            "documents": selected_comparison_documents,
                            "comparison_type": comparison_type,
                            "content": comparison_result,
                        }
                    except Exception as error:
                        error_message = str(error)
                        if "429" in error_message or "rate_limit" in error_message.lower():
                            st.warning(
                                "Groq API rate limit reached. Please wait before "
                                "running the comparison again."
                            )
                        else:
                            st.error(f"Could not compare documents: {error_message}")

        saved_comparison = st.session_state.get("phase4_comparison_result")
        if (
            saved_comparison
            and saved_comparison.get("documents") == selected_comparison_documents
            and saved_comparison.get("comparison_type") == comparison_type
        ):
            st.markdown("---")
            st.markdown("### Comparison Report")
            st.caption(
                "Compared: " + " | ".join(saved_comparison["documents"])
            )
            st.markdown(saved_comparison.get("content", ""))
            st.download_button(
                "⬇️ Download comparison report",
                data=saved_comparison.get("content", ""),
                file_name="multi_document_comparison.md",
                mime="text/markdown",
                key="phase4_download_comparison",
            )
    else:
        st.info(
            "Upload and process at least two different documents to use "
            "Multi-Document Comparison."
        )

st.subheader("💡 Try asking")
suggestions = [
    "Summarize the main concepts.",
    "Explain the important definitions.",
    "What are the key topics in these documents?",
    "Draw a flowchart of RAG.",
]
cols = st.columns(2)
for col, suggestion in zip(cols, suggestions):
    with col:
        if st.button(suggestion, use_container_width=True):
            st.session_state.pending_question = suggestion
            st.rerun()

st.subheader("🌐 Phase 7: Voice & Multilingual Support")
LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Bengali": "bn",
    "Tamil": "ta",
    "Telugu": "te",
    "Marathi": "mr",
    "Urdu": "ur",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
}
phase7_col1, phase7_col2 = st.columns([2, 1])
with phase7_col1:
    answer_language = st.selectbox(
        "Answer language",
        list(LANGUAGES.keys()),
        key="phase7_answer_language",
        help="Answers will be generated in this language. Non-English questions are translated for document search.",
    )
with phase7_col2:
    speak_answers = st.checkbox(
        "Read answers aloud",
        value=False,
        key="phase7_speak_answers",
    )

with st.expander("🎙️ Ask using your voice", expanded=False):
    st.caption("Record your question. Speech recognition detects the spoken language automatically.")
    recorded_audio = st.audio_input("Record your question", key="phase7_voice_recording")
    if st.button("Transcribe recording", key="phase7_transcribe_button", disabled=recorded_audio is None):
        try:
            with st.spinner("Converting speech to text..."):
                transcribed_text = transcribe_audio(recorded_audio.getvalue(), getattr(recorded_audio, "name", "recording.wav"))
            st.session_state.pending_question = transcribed_text
            st.success("Speech converted to text. Your question is ready below.")
            st.code(transcribed_text)
            st.rerun()
        except Exception as voice_error:
            st.error(f"Voice transcription failed: {voice_error}")

st.subheader("💬 Ask Your Documents")

for item in st.session_state.chat_history:
    with st.chat_message("user"):
        st.markdown(item["question"])
    with st.chat_message("assistant"):
        render_answer(item["answer"])
        sources = item.get("sources", [])
        if sources:
            with st.expander("📚 View Sources"):
                for source in sources:
                    filename = source.get(
                        "filename", source.get("file", source.get("source", "Unknown"))
                    )
                    page = source.get(
                        "page_number",
                        source.get("page", source.get("slide", source.get("sheet", "N/A"))),
                    )
                    st.markdown(f"- **{filename}** — Reference: {page}")

question = st.chat_input(
    "Ask a question or request a diagram...",
    key="main_question_input",
)
if not question:
    question = st.session_state.pending_question
st.session_state.pending_question = None

if question and question.strip():
    question = question.strip()
    if vector_store is None:
        st.warning("Please upload and process a document first.")
    else:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and preparing your answer..."):
                try:
                    retrieval_question = question
                    if answer_language != "English":
                        with st.spinner("Preparing your question for multilingual document search..."):
                            retrieval_question = translate_question_to_english(question)
                    answer, sources = answer_question(
                        vector_store,
                        question,
                        answer_language=answer_language,
                        retrieval_query=retrieval_question,
                    )
                    if not answer:
                        answer = "I could not generate an answer. Please try again."
                    render_answer(answer)
                    if speak_answers:
                        try:
                            with st.spinner("Preparing audio response..."):
                                speech_audio = text_to_speech(answer, LANGUAGES[answer_language])
                            st.audio(speech_audio, format="audio/mp3")
                        except Exception as speech_error:
                            st.warning(f"Text-to-speech is unavailable: {speech_error}")

                    if sources:
                        with st.expander("📚 View Sources"):
                            for source in sources:
                                filename = source.get("filename", "Unknown file")
                                page = source.get("page", "N/A")
                                st.markdown(
                                    f"- **{filename}** — Reference: {page}"
                                )
                    else:
                        st.caption(
                            "No uploaded-document sources were used for this answer."
                        )

                    active = st.session_state.chat_sessions[
                        st.session_state.active_chat_id
                    ]
                    active["messages"].append({
                        "question": question,
                        "answer": answer,
                        "sources": sources or [],
                    })
                    if active["title"] == "New conversation":
                        active["title"] = question[:50]
                    save_json(CHAT_HISTORY_FILE, st.session_state.chat_sessions)
                except Exception as error:
                    st.error(f"Could not generate answer: {error}")
                    st.exception(error)
