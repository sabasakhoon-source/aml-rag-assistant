
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(pages, chunk_size=800, chunk_overlap=150):
    """
    Divide extracted PDF pages into smaller text chunks.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
    "\n\n",
    "\n",
    ". ",
    " ",
    ""
]
    )

    chunks = []

    for page in pages:

        page_text = page["text"]

        page_chunks = splitter.split_text(page_text)

        for chunk_index, chunk_text in enumerate(page_chunks):

            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "source": page["source"],
                    "page": page["page"],
                    "chunk_index": chunk_index
                }
            })

    return chunks
