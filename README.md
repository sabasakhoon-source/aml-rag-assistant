# AML & KYC Knowledge Assistant

An AI-powered Retrieval-Augmented Generation (RAG) application designed to help users explore AML (Anti-Money Laundering) and KYC (Know Your Customer) policies and compliance documentation.

The application allows users to upload multiple PDF documents, ask questions in natural language, and receive evidence-based answers with source document and page references.

## Project Overview

This project demonstrates how RAG can be applied to financial crime compliance research.

Instead of relying entirely on an LLM's internal knowledge, the application retrieves relevant information from uploaded documents and provides that evidence to a locally running language model to generate answers.

## Key Features

- Multiple PDF document uploads.
- PDF text extraction and cleaning.
- Document chunking with overlapping text.
- Metadata extraction and preservation.
- Semantic embeddings using Sentence Transformers.
- Persistent vector storage with ChromaDB.
- Similarity-based document retrieval.
- Answer generation using Ollama.
- Source document and page references.
- Basic protection against prompt injection in retrieved documents.
- Streamlit browser interface.

## Architecture

The application follows a Retrieval-Augmented Generation workflow:

1. **Document ingestion:** Users upload PDF documents.
2. **Text extraction:** Text is extracted from PDF pages.
3. **Chunking:** Documents are divided into smaller overlapping sections.
4. **Embedding generation:** Sentence Transformers converts text chunks into vector embeddings.
5. **Vector storage:** ChromaDB stores embeddings, text and metadata.
6. **Retrieval:** Relevant chunks are retrieved based on the user's question.
7. **Generation:** Ollama uses the retrieved evidence to generate an answer.
8. **Citation:** The answer includes source document names and page references.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| PDF processing | PyPDF |
| Text chunking | LangChain Text Splitters |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| Local LLM | Ollama |
| Language model | Qwen 2.5 3B |
| Development environment | Visual Studio Code |

## Project Structure

```text
aml-rag-assistant/
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── document_processor.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── generation.py
│   └── ingest.py
│
├── data/
│   └── uploads/
│
└── chroma_db/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd aml-rag-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Install and start Ollama

Install Ollama and download the model:

```bash
ollama pull qwen2.5:3b
```

Ensure Ollama is running locally before using the application.

### 6. Run the application

```bash
streamlit run app.py
```

The application should open in your browser.

## Security Considerations

The application includes basic safeguards intended to reduce prompt-injection risks:

- Retrieved document content is treated as untrusted input.
- Instructions inside retrieved documents must not override system instructions.
- Answers should be grounded in retrieved evidence.
- The model is instructed not to invent document references.
- The application includes an insufficient-evidence response.

These safeguards are not a guarantee of complete security and require further evaluation before production use.

## Limitations

- The application currently uses a locally running Ollama model.
- Cloud deployment requires a separately configured model-hosting solution.
- Retrieval quality depends on document quality, chunking and similarity settings.
- Scanned PDFs may require OCR support.
- Generated answers must be reviewed against approved policies before being used for compliance decisions.

## Intended Use

This project is intended for educational, research and demonstration purposes.

It is not a replacement for professional AML investigations, institutional compliance procedures, legal advice or regulatory guidance.

## Future Improvements

- Hybrid search combining semantic and keyword retrieval.
- Reranking of retrieved documents.
- Improved document version management.
- OCR support for scanned documents.
- Advanced evaluation of retrieval and answer quality.
- Authentication and access controls.
- Production-ready deployment.

## Author

Developed as a practical AI application project exploring RAG systems, LLM integration, document retrieval and financial crime compliance use cases.