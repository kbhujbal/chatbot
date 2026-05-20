"""Integration tests for /api/qa and /health: LLM and embeddings fully mocked, no network calls."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.config import get_settings
from app.services.vector_store import VectorStoreManager


@pytest.fixture(autouse=True)
def mock_ai_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_doc = Document(
        page_content="The return policy allows refunds within 30 days of purchase.",
        metadata={"source": "uploaded.pdf", "page": 0},
    )
    fake_store = MagicMock()
    fake_store.chroma.similarity_search_with_score.return_value = [(fake_doc, 0.1)]
    fake_store.bm25.get_relevant_documents.return_value = [fake_doc]

    async def fake_build(self: VectorStoreManager, docs: list[Document]) -> MagicMock:
        return fake_store

    monkeypatch.setattr(VectorStoreManager, "build_from_documents", fake_build)

    from app.services import qa_engine as qa_engine_module

    class FakeLLM:
        async def ainvoke(self, messages: object) -> MagicMock:
            resp = MagicMock()
            resp.content = "Items can be returned within 30 days of purchase."
            resp.usage_metadata = {"input_tokens": 20, "output_tokens": 12, "total_tokens": 32}
            return resp

    monkeypatch.setattr(qa_engine_module, "ChatOpenAI", lambda **kwargs: FakeLLM())


def test_qa_endpoint_happy_path(
    client: TestClient,
    sample_pdf_bytes: bytes,
    sample_questions_json: bytes,
) -> None:
    files = {
        "document": ("doc.pdf", sample_pdf_bytes, "application/pdf"),
        "questions": ("q.json", sample_questions_json, "application/json"),
    }
    response = client.post("/api/qa", files=files)

    assert response.status_code == 200
    body = response.json()
    assert "results" in body
    assert "metadata" in body
    assert body["metadata"]["num_questions"] == 2
    assert body["metadata"]["doc_type"] == "pdf"
    assert "processing_time_ms" in body["metadata"]
    assert body["metadata"]["model"]

    assert len(body["results"]) == 2
    for item in body["results"]:
        assert item["question"]
        assert item["status"] in {"answered", "not_found", "error"}
        assert isinstance(item["citations"], list)


def test_qa_endpoint_rejects_oversized_file(
    client: TestClient,
    sample_questions_json: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "MAX_DOC_BYTES", 100)

    big_doc = b"%PDF-" + b"X" * 1000
    files = {
        "document": ("big.pdf", big_doc, "application/pdf"),
        "questions": ("q.json", sample_questions_json, "application/json"),
    }
    response = client.post("/api/qa", files=files)

    assert response.status_code == 413
    body = response.json()
    assert "error" in body
    assert "request_id" in body


def test_qa_endpoint_rejects_wrong_content_type(
    client: TestClient,
    sample_questions_json: bytes,
) -> None:
    files = {
        "document": ("doc.txt", b"this is plain text, not a document", "text/plain"),
        "questions": ("q.json", sample_questions_json, "application/json"),
    }
    response = client.post("/api/qa", files=files)

    assert response.status_code == 415
    body = response.json()
    assert "error" in body
    assert "request_id" in body


def test_qa_endpoint_rejects_too_many_questions(
    client: TestClient,
    sample_pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "MAX_QUESTIONS", 2)

    too_many = json.dumps([f"q{i}?" for i in range(5)]).encode("utf-8")
    files = {
        "document": ("doc.pdf", sample_pdf_bytes, "application/pdf"),
        "questions": ("q.json", too_many, "application/json"),
    }
    response = client.post("/api/qa", files=files)

    assert response.status_code == 422
    body = response.json()
    assert "error" in body
    assert "request_id" in body


def test_qa_endpoint_rejects_malformed_questions_json(
    client: TestClient,
    sample_pdf_bytes: bytes,
) -> None:
    files = {
        "document": ("doc.pdf", sample_pdf_bytes, "application/pdf"),
        "questions": ("q.json", b"not valid json {{{", "application/json"),
    }
    response = client.post("/api/qa", files=files)

    assert response.status_code == 422
    body = response.json()
    assert "error" in body
    assert "request_id" in body


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
