"""Ingestion and question answering.

Pipeline: PDF -> per-page text (pypdf) -> RecursiveCharacterTextSplitter -> local embeddings
-> Chroma. Question -> top-k similarity search -> distance gate -> LLM -> answer + citations.

Design decisions (more in docs/DESIGN_DECISIONS.md):
- Chroma in embedded mode: zero infrastructure, persists to a directory (a Docker volume in
  compose), free. Fine for thousands of chunks; the swap point for a hosted vector DB is this
  file only.
- Cosine distance, with a max-distance gate: if nothing retrieved is close to the question we
  refuse *before* calling the LLM. That is cheaper and harder to talk around than relying only
  on the prompt. The prompt-level refusal rule still covers "related chunk, but no answer".
- Deterministic chunk IDs (file name + index) and delete-before-insert make /upload
  idempotent, so re-running the eval's ingestion step never duplicates chunks.
"""
from __future__ import annotations

import hashlib
import io
import logging
import time
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import Settings
from app.embeddings import LocalMiniLMEmbeddings
from app.llm import AnswerGenerator, build_generator
from app.prompts import REFUSAL_MESSAGE

logger = logging.getLogger("rag")


class EmptyDocumentError(ValueError):
    """Raised when a PDF has no extractable text (for example, a scanned image)."""


@dataclass
class Answer:
    answer: str
    refused: bool
    sources: list[dict]
    latency_ms: int


class RagService:
    def __init__(self, settings: Settings, generator: AnswerGenerator | None = None) -> None:
        self.settings = settings
        self.generator = generator or build_generator(settings)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.store = Chroma(
            collection_name=settings.collection_name,
            embedding_function=LocalMiniLMEmbeddings(),
            persist_directory=settings.chroma_dir,
            collection_metadata={"hnsw:space": "cosine"},
        )

    # ---------- ingestion ----------
    def ingest_pdf(self, filename: str, data: bytes) -> dict:
        reader = PdfReader(io.BytesIO(data))
        pages = [(i + 1, (page.extract_text() or "").strip()) for i, page in enumerate(reader.pages)]
        docs = [
            Document(page_content=text, metadata={"source": filename, "page": page_no})
            for page_no, text in pages
            if text
        ]
        if not docs:
            raise EmptyDocumentError(f"{filename} has no extractable text")

        chunks = self.splitter.split_documents(docs)
        ids = [self._chunk_id(filename, i) for i in range(len(chunks))]
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i

        replaced = self._delete_source(filename)
        self.store.add_documents(chunks, ids=ids)
        logger.info("ingested file=%s pages=%d chunks=%d replaced=%d", filename, len(docs), len(chunks), replaced)
        return {"filename": filename, "pages": len(reader.pages), "chunks": len(chunks), "replaced_chunks": replaced}

    def _delete_source(self, filename: str) -> int:
        existing = self.store.get(where={"source": filename}, include=[])
        if existing["ids"]:
            self.store.delete(ids=existing["ids"])
        return len(existing["ids"])

    @staticmethod
    def _chunk_id(filename: str, index: int) -> str:
        return hashlib.sha1(f"{filename}:{index}".encode()).hexdigest()

    def count_chunks(self) -> int:
        return len(self.store.get(include=[])["ids"])

    # ---------- question answering ----------
    def retrieve(self, question: str) -> list[dict]:
        results = self.store.similarity_search_with_score(question, k=self.settings.top_k)
        return [
            {
                "source": doc.metadata.get("source"),
                "page": doc.metadata.get("page"),
                "chunk_index": doc.metadata.get("chunk_index"),
                "distance": round(float(distance), 4),
                "text": doc.page_content,
            }
            for doc, distance in results
        ]

    def ask(self, question: str) -> Answer:
        start = time.perf_counter()
        chunks = self.retrieve(question)
        relevant = [c for c in chunks if c["distance"] <= self.settings.retrieval_max_distance]

        if not relevant:
            answer = REFUSAL_MESSAGE  # gate: nothing close enough, don't spend an LLM call
        else:
            answer = self.generator.generate(question, relevant)

        refused = answer.strip() == REFUSAL_MESSAGE
        latency_ms = int((time.perf_counter() - start) * 1000)
        logger.info(
            "ask provider=%s chunks=%d relevant=%d refused=%s latency_ms=%d",
            self.settings.llm_provider, len(chunks), len(relevant), refused, latency_ms,
        )
        # When refusing we still return what was retrieved: it is what the eval and a human
        # debugging a wrong refusal both need to see.
        return Answer(answer=answer, refused=refused, sources=relevant if relevant else chunks, latency_ms=latency_ms)
