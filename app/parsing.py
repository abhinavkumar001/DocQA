
"""Turn uploaded files into plain text pages."""

from dataclasses import dataclass
from pathlib import Path

SECTION_CHARS = 4000


@dataclass
class Page:
    number: int
    text: str


def parse_file(path: str | Path, filename: str | None = None) -> list[Page]:
    ext = Path(filename or str(path)).suffix.lower()

    if ext == ".pdf":
        pages = _parse_pdf(path)
    elif ext == ".docx":
        pages = _parse_docx(path)
    elif ext in {".txt", ".md"}:
        pages = _parse_text(path)
    else:
        raise ValueError(
            f"Unsupported file type: {ext or 'unknown'}. "
            "Use PDF, DOCX, TXT or MD."
        )

    pages = [p for p in pages if p.text.strip()]

    if not pages:
        raise ValueError(
            "No extractable text found. If this is a scanned PDF, "
            "it needs OCR first."
        )

    return pages


def _parse_pdf(path) -> list[Page]:
    import fitz

    pages = []
    with fitz.open(str(path)) as doc:
        for number, page in enumerate(doc, start=1):
            pages.append(
                Page(number=number, text=page.get_text("text"))
            )
    return pages


def _parse_docx(path) -> list[Page]:
    from docx import Document

    doc = Document(str(path))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]

    for table in doc.tables:
        for row in table.rows:
            cells = [
                cell.text.strip()
                for cell in row.cells
                if cell.text.strip()
            ]
            if cells:
                parts.append(" | ".join(cells))

    return _sectionize("\n\n".join(parts))


def _parse_text(path) -> list[Page]:
    raw = Path(path).read_bytes()

    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                "Unable to read this text file. "
                "Please save it as UTF-8 or UTF-16."
            ) from exc

    return _sectionize(text)


def _sectionize(text: str, max_chars: int = SECTION_CHARS) -> list[Page]:
    sections = []
    current = ""

    for para in text.split("\n\n"):
        if current and len(current) + len(para) + 2 > max_chars:
            sections.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para

    if current.strip():
        sections.append(current)

    return [
        Page(number=i, text=s)
        for i, s in enumerate(sections, start=1)
    ]
