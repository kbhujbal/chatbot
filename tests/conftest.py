"""Shared pytest fixtures: env bootstrapping, sample uploads, mocked LLM, and FastAPI TestClient."""

import os

os.environ.setdefault("OPENAI_API_KEY", "test-dummy-key")

import json
from io import BytesIO
from typing import Iterator
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter


def _make_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.add_blank_page(width=612, height=792)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    return _make_pdf_bytes()


@pytest.fixture
def sample_questions_json() -> bytes:
    return json.dumps(["What is the return policy?", "Who owns the document?"]).encode("utf-8")


@pytest.fixture
def mock_llm() -> MagicMock:
    llm = MagicMock()
    response = MagicMock()
    response.content = "Mocked default answer."
    response.usage_metadata = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    llm.ainvoke = AsyncMock(return_value=response)
    return llm


@pytest.fixture
def client() -> Iterator[TestClient]:
    from app.main import app

    with TestClient(app) as c:
        yield c
