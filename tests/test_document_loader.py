"""Unit tests for app.services.document_loader: PDF, JSON, and questions parsing."""

import json

import pytest

from app.errors import DocumentParseError
from app.services import document_loader


@pytest.mark.asyncio
async def test_load_questions_accepts_list_format() -> None:
    payload = json.dumps(["What is X?", "What is Y?"]).encode("utf-8")
    result = await document_loader.load_questions(payload)
    assert result == ["What is X?", "What is Y?"]


@pytest.mark.asyncio
async def test_load_questions_accepts_dict_format() -> None:
    keyed = json.dumps({"questions": ["q1", "q2"]}).encode("utf-8")
    assert await document_loader.load_questions(keyed) == ["q1", "q2"]

    numbered = json.dumps({"1": "alpha", "2": "beta", "3": "gamma"}).encode("utf-8")
    assert await document_loader.load_questions(numbered) == ["alpha", "beta", "gamma"]


@pytest.mark.asyncio
async def test_load_questions_rejects_empty_strings() -> None:
    payload = json.dumps(["valid?", "", "also valid?"]).encode("utf-8")
    with pytest.raises(DocumentParseError):
        await document_loader.load_questions(payload)

    whitespace_only = json.dumps(["   ", "real?"]).encode("utf-8")
    with pytest.raises(DocumentParseError):
        await document_loader.load_questions(whitespace_only)


@pytest.mark.asyncio
async def test_load_questions_raises_on_invalid_json() -> None:
    with pytest.raises(DocumentParseError):
        await document_loader.load_questions(b"not valid json {{")


@pytest.mark.asyncio
async def test_load_json_handles_list_of_objects() -> None:
    payload = json.dumps([{"a": 1, "b": "x"}, {"c": 2}]).encode("utf-8")
    docs = await document_loader.load_json(payload)

    assert len(docs) == 2
    assert '"a"' in docs[0].page_content and '"b"' in docs[0].page_content
    assert '"c"' in docs[1].page_content
    for idx, d in enumerate(docs):
        assert d.metadata["source"] == "uploaded.json"
        assert d.metadata["index"] == idx


@pytest.mark.asyncio
async def test_load_pdf_returns_documents_with_page_metadata(sample_pdf_bytes: bytes) -> None:
    docs = await document_loader.load_pdf(sample_pdf_bytes)

    assert len(docs) >= 1
    for d in docs:
        assert d.metadata["source"] == "uploaded.pdf"
        assert "page" in d.metadata
        assert isinstance(d.metadata["page"], int)
