from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    doc_ids: list[str] | None = None  # None / empty = search every document


class DocumentOut(BaseModel):
    id: str
    filename: str
    num_pages: int
    num_chunks: int
    created_at: str
