"""Split page text into overlapping chunks, keeping the page number of each chunk."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.parsing import Page


def chunk_pages(pages: list[Page], chunk_size: int, chunk_overlap: int) -> list[dict]:
    """Return [{"text", "page", "chunk_index"}, ...].

    Chunking is done per page so every chunk maps to exactly one page, which is
    what makes accurate citations ("page 7") possible.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[dict] = []
    index = 0
    for page in pages:
        for piece in splitter.split_text(page.text):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append({"text": piece, "page": page.number, "chunk_index": index})
            index += 1
    return chunks
