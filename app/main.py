"""FastAPI entry point: POST /upload, POST /ask, GET /health.

Design decision: the service object is built once at startup (lifespan) and stored on
app.state. Tests swap it via dependency override instead of patching globals.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.config import get_settings
from app.rag import EmptyDocumentError, RagService

# JSON-ish single-line logs: CloudWatch Logs Insights can parse key=value pairs directly.
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s level=%(levelname)s logger=%(name)s %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag = RagService(get_settings())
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
    result = rag.ask(body.question)
    return AskResponse(
        answer=result.answer,
        refused=result.refused,
        sources=[Source(**s) for s in result.sources],
        model=rag.settings.model_name,
        latency_ms=result.latency_ms,
    )
