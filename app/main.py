"""FastAPI application: upload documents, list/delete them, and ask questions."""
import json
import logging
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app import config
from app import database as db
from app.schemas import AskRequest, DocumentOut

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_pipeline():
    # Imported lazily so the API starts fast and models load on first real use.
    from app.rag import get_pipeline as _get_pipeline

    return _get_pipeline()


@asynccontextmanager
async def lifespan(_: FastAPI):
    config.ensure_dirs()
    db.init_db()
    yield


app = FastAPI(title="DocQA RAG API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "llm_model": config.GEMINI_MODEL,
        "api_key_configured": bool(config.GEMINI_API_KEY),
    }


@app.post("/upload", response_model=DocumentOut)
def upload(file: Annotated[UploadFile, File(...)]) -> dict:
    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(config.ALLOWED_EXTENSIONS)}",
        )

    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File is larger than {config.MAX_UPLOAD_MB} MB.")

    config.ensure_dirs()
    stored_path = config.UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    stored_path.write_bytes(data)
    try:
        return get_pipeline().ingest(stored_path, filename)
    except ValueError as exc:  # unreadable / empty document
        stored_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        stored_path.unlink(missing_ok=True)
        logger.exception("Failed to ingest %s", filename)
        raise HTTPException(status_code=500, detail="Failed to process the document.")


@app.get("/documents", response_model=list[DocumentOut])
def list_documents() -> list[dict]:
    return db.list_documents()


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict:
    if db.get_document(doc_id) is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    get_pipeline().delete_document(doc_id)
    return {"deleted": doc_id}


@app.post("/ask")
def ask(request: AskRequest) -> StreamingResponse:
    """Stream the answer as Server-Sent Events (one JSON object per `data:` line)."""
    session_id = request.session_id or uuid.uuid4().hex

    def event_stream() -> Iterator[str]:
        try:
            pipeline = get_pipeline()
            for event in pipeline.ask_stream(request.question, session_id, request.doc_ids):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            logger.exception("Streaming failed")
            yield f"data: {json.dumps({'type': 'error', 'data': str(exc)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.delete("/history/{session_id}")
def clear_history(session_id: str) -> dict:
    db.clear_history(session_id)
    return {"cleared": session_id}
