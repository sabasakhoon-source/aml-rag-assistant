import os
import streamlit as st
from pathlib import Path

# Load cloud secrets into environment variables
try:
    for key in ("GEMINI_API_KEY", "QDRANT_URL", "QDRANT_API_KEY"):
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

from src.vector_store import get_document_summary, delete_document


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AML & KYC Knowledge Assistant",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# VISUAL DESIGN — DARK NAVY + ELECTRIC BLUE
# No additional Python packages required.
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --navy-950: #07111f;
        --navy-900: #0a1628;
        --navy-850: #0d1b30;
        --navy-800: #10213a;
        --blue-500: #2583ff;
        --blue-400: #50a2ff;
        --blue-300: #83bdff;
        --text-main: #edf4ff;
        --text-muted: #9db0ca;
        --line: rgba(130, 170, 225, 0.17);
    }

    .stApp {
        background:
            radial-gradient(circle at 82% 4%, rgba(37,131,255,0.13), transparent 28%),
            linear-gradient(145deg, #07111f 0%, #0a1628 55%, #0b1930 100%);
        color: var(--text-main);
    }

    [data-testid="stHeader"] {
        background: rgba(7, 17, 31, 0.72);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #081426 0%, #0c1b31 100%);
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.4rem;
    }

    .brand-mark {
        display: flex;
        align-items: center;
        gap: 11px;
        margin: 0.3rem 0 1.4rem 0;
    }

    .brand-icon {
        width: 42px;
        height: 42px;
        border-radius: 13px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-size: 21px;
        background: linear-gradient(135deg, #1675f5, #55a7ff);
        box-shadow: 0 0 25px rgba(37,131,255,0.35);
    }

    .brand-name {
        color: #f3f7ff;
        font-weight: 750;
        font-size: 1.03rem;
        line-height: 1.2;
    }

    .brand-caption {
        color: #8fa6c6;
        font-size: 0.72rem;
        margin-top: 3px;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 2rem 2.1rem;
        border: 1px solid rgba(91, 157, 255, 0.24);
        border-radius: 22px;
        background:
            radial-gradient(circle at 88% 18%, rgba(37,131,255,0.23), transparent 27%),
            linear-gradient(120deg, rgba(16, 36, 64, 0.98), rgba(9, 24, 44, 0.96));
        box-shadow: 0 18px 55px rgba(0,0,0,0.22);
        margin-bottom: 1.4rem;
    }

    .hero-eyebrow {
        color: #78b5ff;
        font-size: 0.75rem;
        font-weight: 750;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 0.65rem;
    }

    .hero h1 {
        color: #f4f8ff;
        font-size: clamp(1.8rem, 3vw, 2.65rem);
        line-height: 1.12;
        margin: 0 0 0.75rem 0;
        font-weight: 780;
    }

    .hero p {
        color: #b4c6df;
        font-size: 1rem;
        line-height: 1.65;
        max-width: 760px;
        margin: 0;
    }

    .orb-wrap {
        position: absolute;
        right: 7%;
        top: 50%;
        transform: translateY(-50%);
        width: 118px;
        height: 118px;
        display: flex;
        align-items: center;
        justify-content: center;
        pointer-events: none;
    }

    .orb {
        width: 76px;
        height: 76px;
        border-radius: 50%;
        background: radial-gradient(circle at 35% 30%, #d7ecff 0%, #5db0ff 18%, #1675f5 52%, #103d91 100%);
        box-shadow: 0 0 25px rgba(44,145,255,0.8), 0 0 65px rgba(37,131,255,0.42);
        animation: orb-pulse 3.2s ease-in-out infinite;
    }

    .orb-ring {
        position: absolute;
        width: 112px;
        height: 112px;
        border: 1px solid rgba(105,178,255,0.52);
        border-radius: 50%;
        animation: ring-pulse 3.2s ease-out infinite;
    }

    @keyframes orb-pulse {
        0%, 100% { transform: scale(0.94); filter: brightness(0.96); }
        50% { transform: scale(1.06); filter: brightness(1.18); }
    }

    @keyframes ring-pulse {
        0% { transform: scale(0.78); opacity: 0.8; }
        100% { transform: scale(1.2); opacity: 0; }
    }

    .section-kicker {
        color: #70b0ff;
        text-transform: uppercase;
        letter-spacing: 0.13em;
        font-size: 0.72rem;
        font-weight: 750;
        margin: 0 0 0.35rem 0;
    }

    .section-title {
        color: #f0f6ff;
        font-size: 1.35rem;
        font-weight: 730;
        margin: 0 0 0.35rem 0;
    }

    .section-description {
        color: #9fb2ce;
        margin: 0 0 1rem 0;
        line-height: 1.55;
    }

    .panel {
        border: 1px solid var(--line);
        border-radius: 17px;
        background: rgba(14, 31, 54, 0.78);
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
    }

    .metric-card {
        border: 1px solid rgba(104, 164, 245, 0.2);
        border-radius: 15px;
        background: linear-gradient(145deg, rgba(20, 47, 81, 0.86), rgba(12, 29, 51, 0.9));
        padding: 1rem 1.1rem;
        min-height: 92px;
    }

    .metric-label {
        color: #9db4d3;
        font-size: 0.78rem;
        margin-bottom: 0.35rem;
    }

    .metric-value {
        color: #f4f8ff;
        font-size: 1.55rem;
        font-weight: 760;
    }

    .status-pill {
        display: inline-block;
        color: #9bcaff;
        background: rgba(37,131,255,0.12);
        border: 1px solid rgba(80,162,255,0.28);
        border-radius: 999px;
        padding: 0.28rem 0.65rem;
        font-size: 0.72rem;
        font-weight: 650;
    }

    .stButton > button {
        border: 1px solid rgba(95, 166, 255, 0.55);
        border-radius: 10px;
        color: white;
        background: linear-gradient(135deg, #1675f5, #258bff);
        font-weight: 680;
        min-height: 2.65rem;
        transition: all 0.18s ease;
        box-shadow: 0 5px 18px rgba(22,117,245,0.16);
    }

    .stButton > button:hover {
        border-color: #9bcaff;
        color: white;
        background: linear-gradient(135deg, #258bff, #409eff);
        transform: translateY(-1px);
        box-shadow: 0 8px 24px rgba(22,117,245,0.28);
    }

    .stTextInput input, .stTextArea textarea {
        background: rgba(7, 19, 35, 0.85);
        color: #edf4ff;
        border: 1px solid rgba(130,170,225,0.25);
        border-radius: 10px;
    }

    [data-testid="stFileUploader"] {
        border: 1px dashed rgba(83, 157, 255, 0.5);
        border-radius: 14px;
        background: rgba(14, 38, 67, 0.35);
        padding: 0.5rem;
    }

    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        background: rgba(12, 28, 49, 0.72);
    }

    [data-testid="stTabs"] button {
        color: #a9bdd8;
        font-weight: 650;
    }

    [data-testid="stTabs"] button[aria-selected="true"] {
        color: #75b7ff;
    }

    hr {
        border-color: var(--line);
    }

    .footer-note {
        color: #8298b7;
        font-size: 0.76rem;
        text-align: center;
        padding: 1.3rem 0 0.6rem 0;
    }

    @media (max-width: 850px) {
        .orb-wrap { opacity: 0.22; right: 2%; }
        .hero { padding: 1.5rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand-mark">
            <div class="brand-icon">⌕</div>
            <div>
                <div class="brand-name">AML KNOWLEDGE AI</div>
                <div class="brand-caption">Research workspace</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<span class="status-pill">● Local AI workspace</span>', unsafe_allow_html=True)
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Assistant", "Document Library", "About"],
        label_visibility="visible",
    )

    st.divider()
    st.caption("Built for AML & KYC research")
    st.caption("Powered by retrieval-augmented generation")


# ============================================================
# HERO HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-eyebrow">Financial Crime • Compliance • Knowledge</div>
        <h1>AML &amp; KYC Knowledge Assistant</h1>
        <p>
            Your AI-powered research workspace for exploring AML and KYC
            policies, procedures, and compliance documentation. Upload
            documents, ask questions, and receive evidence-based answers
            with source references.
        </p>
        <div class="orb-wrap">
            <div class="orb-ring"></div>
            <div class="orb"></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# ASSISTANT PAGE
# ============================================================

if page == "Assistant":
    try:
        documents = get_document_summary()
        document_count = len(documents) if documents else 0
        total_chunks = sum(int(doc.get("total_chunks", 0)) for doc in documents) if documents else 0
    except Exception:
        document_count = 0
        total_chunks = 0

    metric_1, metric_2, metric_3 = st.columns(3)
    with metric_1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Indexed documents</div>'
            f'<div class="metric-value">{document_count}</div></div>',
            unsafe_allow_html=True,
        )
    with metric_2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Knowledge chunks</div>'
            f'<div class="metric-value">{total_chunks}</div></div>',
            unsafe_allow_html=True,
        )
    with metric_3:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Assistant status</div>'
            '<div class="metric-value" style="font-size:1.12rem;">Ready to research</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    upload_tab, ask_tab = st.tabs(["＋  Add documents", "✧  Ask the assistant"])

    with upload_tab:
        st.markdown('<div class="section-kicker">Knowledge ingestion</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Upload AML/KYC documents</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-description">Add one or more PDF policies, procedures, or training documents to your searchable knowledge library.</p>',
            unsafe_allow_html=True,
        )

        uploaded_files = st.file_uploader(
            "Choose PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            help="You can select multiple PDF files.",
        )

        if uploaded_files:
            st.markdown("**Selected files**")
            for uploaded_file in uploaded_files:
                file_size = uploaded_file.size / 1024
                st.write(f"📄  {uploaded_file.name}  ·  {file_size:.1f} KB")
            st.caption(f"{len(uploaded_files)} document(s) selected.")

        if st.button("Process documents", key="process_documents", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one PDF.")
            else:
                upload_directory = Path("data/uploads")
                upload_directory.mkdir(parents=True, exist_ok=True)

                from src.ingest import ingest_uploaded_files

                uploaded_paths = []
                for uploaded_file in uploaded_files:
                    safe_name = Path(uploaded_file.name).name
                    file_path = upload_directory / safe_name

                    if file_path.exists():
                        uploaded_paths.append(file_path)
                    else:
                        with open(file_path, "wb") as file:
                            file.write(uploaded_file.getbuffer())
                        uploaded_paths.append(file_path)

                if uploaded_paths:
                    try:
                        with st.spinner("Reading documents, creating embeddings, and updating the knowledge base..."):
                            ingest_uploaded_files(uploaded_paths)

                        st.success(f"Successfully processed {len(uploaded_paths)} document(s).")
                        st.rerun()
                    except Exception as e:
                        st.error("Document processing failed.")
                        st.exception(e)

    with ask_tab:
        st.markdown('<div class="section-kicker">Evidence-based research</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">What would you like to investigate?</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-description">Ask a question about the documents in your indexed knowledge library. The assistant will retrieve relevant passages and generate an answer.</p>',
            unsafe_allow_html=True,
        )

        question = st.text_input(
            "Your question",
            placeholder="e.g. What are the key requirements for enhanced due diligence?",
            label_visibility="collapsed",
            key="aml_question",
        )

        if st.button("Ask assistant  →", key="ask_assistant", use_container_width=True):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                try:
                    with st.spinner("Searching your AML documents and preparing an evidence-based answer..."):
                        from src.retrieval import retrieve_chunks
                        from src.generation import generate_answer

                        retrieval_results = retrieve_chunks(
                            question,
                            top_k=10,
                            max_per_source=10,
                            max_distance=1.0,
                        )

                        answer = generate_answer(question, retrieval_results)

                    st.markdown("---")
                    st.markdown('<div class="section-kicker">Assistant response</div>', unsafe_allow_html=True)
                    st.markdown('<div class="section-title">Answer</div>', unsafe_allow_html=True)
                    st.markdown(answer)

                    with st.expander("📚  View source documents", expanded=True):
                        sources = set()
                        for metadata in retrieval_results["metadatas"][0]:
                            source = metadata.get("source", "Unknown source")
                            page_number = metadata.get("page", "Unknown page")
                            sources.add((source, page_number))

                        if sources:
                            for source, page_number in sorted(sources):
                                st.write(f"📄  **{source}**  ·  Page {page_number}")
                        else:
                            st.info("No source references were returned for this answer.")

                except Exception as e:
                    st.error("The assistant could not complete the request.")
                    st.exception(e)

    st.markdown(
        '<div class="footer-note">For research and training purposes. Verify important compliance decisions against approved institutional policies and applicable regulatory requirements.</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# DOCUMENT LIBRARY PAGE
# ============================================================

elif page == "Document Library":
    st.markdown('<div class="section-kicker">Your knowledge base</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Indexed document library</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-description">Review the documents currently indexed by the assistant and remove documents when they are no longer needed.</p>',
        unsafe_allow_html=True,
    )

    try:
        documents = get_document_summary()

        if documents:
            for document in documents:
                with st.expander(f"📄  {document['source']}"):
                    detail_col_1, detail_col_2, detail_col_3 = st.columns(3)
                    with detail_col_1:
                        st.metric("Document ID", str(document["document_id"]))
                    with detail_col_2:
                        st.metric("Chunks", document["total_chunks"])
                    with detail_col_3:
                        st.metric("Pages", document["total_pages"])

                    delete_key = f"delete_{document['document_id']}"

                    if st.button("Remove document", key=delete_key):
                        st.session_state[f"confirm_{delete_key}"] = True

                    if st.session_state.get(f"confirm_{delete_key}", False):
                        st.warning(
                            f"Are you sure you want to remove {document['source']}? "
                            "This will delete its indexed chunks."
                        )

                        confirm_col, cancel_col = st.columns(2)

                        with confirm_col:
                            if st.button("Confirm delete", key=f"confirm_button_{delete_key}"):
                                deleted_chunks = delete_document(document["document_id"])

                                uploaded_pdf = (
                                    Path("data/uploads")
                                    / Path(document["source"]).name
                                )

                                if deleted_chunks > 0:
                                    if uploaded_pdf.exists():
                                        uploaded_pdf.unlink()

                                    st.success(
                                        f"Document removed. {deleted_chunks} chunks deleted."
                                    )
                                else:
                                    st.warning(
                                        "No indexed chunks were found. "
                                        "The uploaded file was not deleted."
                                    )

                                st.session_state.pop(f"confirm_{delete_key}", None)
                                st.rerun()

                        with cancel_col:
                            if st.button("Cancel", key=f"cancel_button_{delete_key}"):
                                st.session_state.pop(f"confirm_{delete_key}", None)
                                st.rerun()
        else:
            st.info("Your document library is empty. Add PDFs from the Assistant page to get started.")

    except Exception as e:
        st.error("Unable to load the document library.")
        st.exception(e)


# ============================================================
# ABOUT PAGE
# ============================================================

elif page == "About":
    st.markdown('<div class="section-kicker">Project information</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">About this assistant</div>', unsafe_allow_html=True)
    st.markdown(
        """
        This application demonstrates how Retrieval-Augmented Generation (RAG)
        can support financial crime compliance research by grounding generated
        responses in documents supplied to the knowledge base.
        """
    )

    st.markdown("#### How it works")
    steps = [
        ("01", "Document ingestion", "Upload PDF policies and procedures."),
        ("02", "Text extraction", "Extract text and page information from the documents."),
        ("03", "Chunking and embeddings", "Split text into overlapping sections and convert them into embeddings."),
        ("04", "Vector storage", "Store searchable document chunks and metadata in ChromaDB."),
        ("05", "Retrieval", "Find relevant passages for the user's question."),
        ("06", "Answer generation", "Use the retrieved evidence to generate a response with source references."),
    ]

    for number, heading, description in steps:
        with st.container(border=True):
            st.markdown(f"**{number}  ·  {heading}**")
            st.caption(description)

    st.markdown("#### Technology stack")
    st.write(
        "- Python and Streamlit\n"
        "- PyPDF for PDF processing\n"
        "- LangChain Text Splitters for chunking\n"
        "- Sentence Transformers for embeddings\n"
        "- ChromaDB for vector storage\n"
        "- Ollama with Qwen 2.5 3B for local answer generation"
    )

    st.warning(
        "This project is intended for educational, research, and demonstration purposes. "
        "It is not a replacement for professional AML investigations, institutional "
        "compliance procedures, legal advice, or regulatory guidance."
    )
