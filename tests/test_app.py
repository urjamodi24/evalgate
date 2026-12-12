"""API tests for the RAG app, using the offline `extractive` provider and a temp Chroma dir.
They exercise real PDF parsing, chunking, local embeddings and retrieval; only the LLM is swapped."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.prompts import REFUSAL_MESSAGE

PDF = Path(__file__).resolve().parents[1] / "eval" / "documents" / "lumora_employee_handbook.pdf"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("CHROMA_COLLECTION", "test")
    get_settings.cache_clear()
    from app.main import app

    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


def _upload(client):
    with PDF.open("rb") as fh:
        return client.post("/upload", files={"file": (PDF.name, fh, "application/pdf")})


def test_upload_then_ask_returns_answer_with_citation(client):
    r = _upload(client)
    assert r.status_code == 200, r.text
    assert r.json()["chunks"] > 0

    r = client.post("/ask", json={"question": "How many days of paid time off do full-time employees get per year?"})
    body = r.json()
    assert r.status_code == 200
    assert "22" in body["answer"]
    assert body["refused"] is False
    assert body["sources"][0]["source"] == PDF.name


def test_reupload_is_idempotent(client):
    first = _upload(client).json()
    second = _upload(client).json()
    assert second["replaced_chunks"] == first["chunks"]
    assert client.get("/health").json()["chunks_indexed"] == first["chunks"]


def test_unrelated_question_is_refused(client):
    _upload(client)
    body = client.post("/ask", json={"question": "What is the capital of Australia?"}).json()
    assert body["answer"] == REFUSAL_MESSAGE
    assert body["refused"] is True


def test_ask_with_empty_index_refuses(client):
    body = client.post("/ask", json={"question": "How many PTO days do I get?"}).json()
    assert body["refused"] is True


def test_rejects_non_pdf(client):
    r = client.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_fake_pdf_extension(client):
    r = client.post("/upload", files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 415


def test_question_validation(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_seed_documents_on_startup(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("CHROMA_COLLECTION", "seeded")
    monkeypatch.setenv("SEED_DOCS_DIR", str(PDF.parent))
    get_settings.cache_clear()
    from app.main import app

    with TestClient(app) as c:
        assert c.get("/health").json()["chunks_indexed"] > 0
        body = c.post("/ask", json={"question": "How many days of paid time off do full-time employees get per year?"}).json()
        assert "22" in body["answer"]
    get_settings.cache_clear()


def test_llm_unavailable_returns_503_with_retry_after(client):
    from app.retry import LLMUnavailableError

    class Exhausted:
        def generate(self, question, chunks):
            raise LLMUnavailableError("tokens per day exhausted", retry_after=3600)

    _upload(client)
    client.app.state.rag.generator = Exhausted()
    r = client.post("/ask", json={"question": "How many days of paid time off do full-time employees get per year?"})
    assert r.status_code == 503
    assert r.headers["retry-after"] == "3600"
    assert "tokens per day" in r.json()["detail"]
