
import streamlit as st
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="AML RAG Assistant",
    page_icon="🔍",
    layout="wide"
)

# Application heading
st.title("AML & KYC Knowledge Assistant")

st.markdown(
    """
    Your AI-powered research assistant for exploring AML and KYC
    policies, procedures, and compliance documentation.

    Upload your documents, ask questions in natural language,
    and receive evidence-based answers with document references.
    """
)

st.info(
    "For research and training purposes. Always verify important "
    "compliance decisions against approved institutional policies "
    "and applicable regulatory requirements."
)

# PDF document upload
st.subheader("Upload AML/KYC Documents")

uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    st.write("### Selected documents")

    for uploaded_file in uploaded_files:
        file_size = uploaded_file.size / 1024

        st.write(
            f"📄 {uploaded_file.name} — {file_size:.1f} KB"
        )

    st.caption(
        f"{len(uploaded_files)} document(s) selected."
    )

# Process uploaded documents
if st.button("Process Documents"):

    if uploaded_files:

        upload_directory = Path("data/uploads")
        upload_directory.mkdir(parents=True, exist_ok=True)

        from src.ingest import ingest_uploaded_files

        uploaded_paths = []

        for uploaded_file in uploaded_files:
            file_path = upload_directory / uploaded_file.name

            with open(file_path, "wb") as file:
                file.write(uploaded_file.getbuffer())

            uploaded_paths.append(file_path)

        try:
             with st.spinner("Processing uploaded documents..."):
                ingest_uploaded_files(uploaded_paths)

             st.success("Document ingestion process completed.")

        except Exception as e:
            st.error("Document processing failed.")
            st.exception(e)

    else:
        st.warning("Please upload at least one PDF.")

# Question input
question = st.text_input(
    "Ask an AML or KYC question:"
)


# Submit button
if st.button("Ask Assistant"):
    if question:
        with st.spinner("Searching AML documents and generating answer..."):

            from src.retrieval import retrieve_chunks
            from src.generation import generate_answer

            retrieval_results = retrieve_chunks(
                question,
                top_k=5,
                max_distance=0.80
)

            answer = generate_answer(
                question,
                retrieval_results
            )

        st.subheader("Answer")
        st.markdown(answer)

        # Display retrieved source documents
        with st.expander("View source documents"):
            sources = set()

            for metadata in retrieval_results["metadatas"][0]:
                source = metadata.get("source", "Unknown source")
                page = metadata.get("page", "Unknown page")

                sources.add((source, page))

            for source, page in sorted(sources):
                st.write(f"📄 {source} — Page {page}")

    else:
        st.warning("Please enter a question.")

