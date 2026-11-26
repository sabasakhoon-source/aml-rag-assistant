import re
from pathlib import Path
from pypdf import PdfReader


def load_pdf(file_path):
    """
    Load a PDF and extract text page by page.
    """

    pdf_path = Path(file_path)

    reader = PdfReader(str(pdf_path))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""
        text = clean_text(text)

        pages.append({
            "page": page_number,
            "text": text,
            "source": pdf_path.name
        })

    return pages

def clean_text(text):
    """
    Clean extracted PDF text.
    """

    # Replace multiple spaces and tabs with one space
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove unnecessary spaces at the beginning
    # and end of the text
    text = text.strip()

    return text


def load_text(file_path):
    """
    Load a TXT document and return it
    in the same format as PDF pages.
    """
    text_path = Path(file_path)

    text = text_path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    text = clean_text(text)

    return [{
        "page": 1,
        "text": text,
        "source": text_path.name
    }]


def extract_metadata(text):
    """
    Extract document metadata from PDF text.
    """

    metadata = {}

    # Extract Effective Date
    effective_date = re.search(
    r"Effective date\s+(.+)",
    text
)

    if effective_date:
        metadata["effective_date"] = effective_date.group(1).strip()


    # Extract Owner
    owner = re.search(
    r"Owner\s+(.+)",
    text
)

    if owner:
        metadata["owner"] = owner.group(1).strip()


    # Extract Classification
    classification = re.search(
    r"Classification\s+(.+)",
    text
)

    if classification:
        metadata["classification"] = classification.group(1).strip()

    # Extract Document ID
    document_id = re.search(
        r"Document ID\s+([A-Z0-9-]+)",
        text
    )

    if document_id:
        metadata["document_id"] = document_id.group(1)

    # Extract Version
    version = re.search(
        r"Version\s+([\d.]+)",
        text
    )

    if version:
        metadata["version"] = version.group(1)

    return metadata

