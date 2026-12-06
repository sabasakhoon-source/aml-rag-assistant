
import streamlit as st
from pathlib import Path

from src.vector_store import get_document_summary, delete_document


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AML RAG Assistant",
    page_icon="🔎",
    layout="wide"
)


# ==========================================
# 2. APPLICATION HEADING
# ==========================================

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


# ==========================================
# 3. PDF DOCUMENT UPLOAD
# ==========================================

st.subheader("Upload AML/KYC Documents")

uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


# ==========================================
# 4. DISPLAY SELECTED DOCUMENTS
# ==========================================

if uploaded_files:

    st.write("### Selected documents")

    for uploaded_file in uploaded_files:

        file_size = uploaded_file.size / 1024

        st.write(
            f"📄 {uploaded_file.name} - {file_size:.1f} KB"
        )

    st.caption(
        f"{len(uploaded_files)} document(s) selected."
    )


# ==========================================
# 5. PROCESS UPLOADED DOCUMENTS
# ==========================================

if st.button("Process Documents"):

    print("PROCESS BUTTON CLICKED")

    print(
        "UPLOADED FILES:",
        [f.name for f in uploaded_files]
        if uploaded_files else []
    )

    if uploaded_files:

        upload_directory = Path("data/uploads")

        upload_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        from src.ingest import ingest_uploaded_files

        uploaded_paths = []

        for uploaded_file in uploaded_files:

            file_path = upload_directory / uploaded_file.name

            if file_path.exists():

                # Reuse the saved file
                uploaded_paths.append(file_path)

            else:

                # Save a new upload
                with open(file_path, "wb") as file:

                    file.write(uploaded_file.getbuffer())

                uploaded_paths.append(file_path)

        if uploaded_paths:

            try:

                with st.spinner("Processing uploaded documents..."):

                    ingest_uploaded_files(uploaded_paths)

                st.success(
                    f"Successfully processed "
                    f"{len(uploaded_paths)} new document(s)."
                )

            except Exception as e:

                st.error("Document processing failed.")

                st.exception(e)

        else:

            st.warning(
                "No new documents were processed. "
                "All selected files already exist."
            )

    else:

        st.warning("Please upload at least one PDF.")


# ==========================================
# 6. INDEXED DOCUMENT LIBRARY
# ==========================================

st.subheader("Indexed Document Library")

try:

    documents = get_document_summary()

    if documents:

        for document in documents:

            with st.expander(document["source"]):

                st.write(
                    f"Document ID: {document['document_id']}"
                )

                st.write(
                    f"Total chunks: {document['total_chunks']}"
                )

                st.write(
                    f"Total pages: {document['total_pages']}"
                )

                delete_key = f"delete_{document['document_id']}"

                # Request document removal
                if st.button(
                    "Remove Document",
                    key=delete_key
                ):

                    st.session_state[
                        f"confirm_{delete_key}"
                    ] = True

                # Confirm document removal
                if st.session_state.get(
                    f"confirm_{delete_key}",
                    False
                ):

                    st.warning(
                        f"Are you sure you want to remove "
                        f"{document['source']}? "
                        "This will delete its indexed chunks."
                    )

                    confirm_col, cancel_col = st.columns(2)

                    with confirm_col:

                        if st.button(
                            "Confirm Delete",
                            key=f"confirm_button_{delete_key}"
                        ):

                            deleted_chunks = delete_document(
                                document["document_id"]
                            )

                            uploaded_pdf = (
                                Path("data/uploads")
                                / Path(document["source"]).name
                            )

                            if deleted_chunks > 0:

                                if uploaded_pdf.exists():

                                    uploaded_pdf.unlink()

                                st.success(
                                    f"Document removed. "
                                    f"{deleted_chunks} chunks deleted."
                                )

                            else:

                                st.warning(
                                    "No indexed chunks were found. "
                                    "The uploaded file was not deleted."
                                )

                            st.session_state.pop(
                                f"confirm_{delete_key}",
                                None
                            )

                            st.rerun()

                    with cancel_col:

                        if st.button(
                            "Cancel",
                            key=f"cancel_button_{delete_key}"
                        ):

                            st.session_state.pop(
                                f"confirm_{delete_key}",
                                None
                            )

                            st.rerun()

    else:

        st.info("No documents have been indexed yet.")

except Exception as e:

    st.error("Unable to load the document library.")

    st.exception(e)


# ==========================================
# 7. QUESTION INPUT
# ==========================================

st.subheader("Ask an AML or KYC Question")

question = st.text_input(
    "Ask an AML or KYC question:"
)


# ==========================================
# 8. SUBMIT QUESTION AND GENERATE ANSWER
# ==========================================

if st.button("Ask Assistant"):

    if question:

        with st.spinner(
            "Searching AML documents and generating answer..."
        ):

            from src.retrieval import retrieve_chunks

            from src.generation import generate_answer

            # Retrieve relevant document chunks
            retrieval_results = retrieve_chunks(
                question,
                top_k=3,
                max_distance=0.80
            )

            # Generate evidence-based answer
            answer = generate_answer(
                question,
                retrieval_results
            )

        # Display generated answer
        st.subheader("Answer")

        st.markdown(answer)

        # ==================================
        # 9. DISPLAY RETRIEVED SOURCE DOCUMENTS
        # ==================================

        with st.expander("View source documents"):

            sources = set()

            for metadata in retrieval_results["metadatas"][0]:

                source = metadata.get(
                    "source",
                    "Unknown source"
                )

                page = metadata.get(
                    "page",
                    "Unknown page"
                )

                sources.add((source, page))

            for source, page in sorted(sources):

                st.write(
                    f"📄 {source} - Page {page}"
                )

    else:

        st.warning("Please enter a question.")
