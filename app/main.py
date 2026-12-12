"""FastAPI entry point: POST /upload, POST /ask, GET /health.

Design decision: the service object is built once at startup (lifespan) and stored on
app.state. Tests swap it via dependency override instead of patching globals.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.config import get_settings
from app.rag import EmptyDocumentError, RagService
from app.retry import LLMUnavailableError

# JSON-ish single-line logs: CloudWatch Logs Insights can parse key=value pairs directly.
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s level=%(levelname)s logger=%(name)s %(message)s",
)


logger = logging.getLogger("app")


def seed_documents(rag: RagService, directory: str) -> int:
    """Index the PDFs in SEED_DOCS_DIR if the index is empty.

    Free hosts (Render's free tier) have no persistent disk: every restart or spin-down starts
    with an empty Chroma directory. Seeding the demo documents on startup means the live URL
    answers questions right away instead of after a manual upload. Upload stays idempotent, so
    the eval re-uploading the same files changes nothing.
    """
    if rag.count_chunks() > 0:
        return 0
    seeded = 0
    for pdf in sorted(Path(directory).glob("*.pdf")):
        rag.ingest_pdf(pdf.name, pdf.read_bytes())
        seeded += 1
    logger.info("seeded documents=%d from=%s", seeded, directory)
    return seeded


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag = RagService(get_settings())
    if seed_dir := os.getenv("SEED_DOCS_DIR"):
        seed_documents(app.state.rag, seed_dir)
    yield


app = FastAPI(
    title="RAG app under evaluation",
    version="1.0.0",
    description="Minimal RAG service. The evaluation harness in eval/ is the point of this repo.",
    lifespan=lifespan,
)


def get_rag(request: Request) -> RagService:
    return request.app.state.rag


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)


class Source(BaseModel):
    source: str | None
    page: int | None
    chunk_index: int | None
    distance: float
    text: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[Source]
    model: str
    latency_ms: int


class UploadResponse(BaseModel):
    filename: str
    pages: int
    chunks: int
    replaced_chunks: int


@app.get("/health")
def health(rag: RagService = Depends(get_rag)) -> dict:
    return {"status": "ok", "chunks_indexed": rag.count_chunks(), "config": rag.settings.public_dict()}


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...), rag: RagService = Depends(get_rag)) -> UploadResponse:
    name = os.path.basename(file.filename or "")
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only .pdf files are accepted")
    data = await file.read()
    if len(data) > rag.settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File larger than {rag.settings.max_upload_mb} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(status_code=415, detail="File is not a valid PDF")
    try:
        result = rag.ingest_pdf(name, data)
    except EmptyDocumentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return UploadResponse(**result)


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, rag: RagService = Depends(get_rag)) -> AskResponse:
    # Sync endpoint on purpose: LangChain's invoke() and Chroma are blocking, and FastAPI runs
    # sync endpoints in a threadpool, which keeps the event loop free.
    try:
        result = rag.ask(body.question)
    except LLMUnavailableError as exc:
        # The model provider is rate-limiting or down. Say so with a 503 and a Retry-After the
        # client can honor, instead of an opaque 500.
        logger.error("ask llm_unavailable error=%s", exc)
        retry_after = str(int(exc.retry_after)) if exc.retry_after else "30"
        raise HTTPException(
            status_code=503, detail=f"LLM provider unavailable: {exc}"[:500], headers={"Retry-After": retry_after}
        ) from exc
    return AskResponse(
        answer=result.answer,
        refused=result.refused,
        sources=[Source(**s) for s in result.sources],
        model=rag.settings.model_name,
        latency_ms=result.latency_ms,
    )
