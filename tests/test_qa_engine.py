"""Unit tests for app.services.qa_engine with mocked hybrid retriever and LLM (no real OpenAI calls)."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.documents import Document

from app.config import get_settings
from app.models.schemas import AnswerStatus
from app.services.qa_engine import QAEngine


@pytest.fixture
def engine(mock_llm: MagicMock) -> QAEngine:
    eng = QAEngine(get_settings())
    eng._llm = mock_llm
    return eng


@pytest.fixture
def mock_retriever() -> MagicMock:
    r = MagicMock()
    r.chroma.similarity_search_with_score.return_value = []
    r.bm25.get_relevant_documents.return_value = []
    return r


def _fake_doc(idx: int) -> Document:
    return Document(
        page_content=f"Document context chunk {idx}. Contains relevant information for testing.",
        metadata={"source": "uploaded.pdf", "page": idx},
    )


def _mock_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.content = content
    resp.usage_metadata = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    return resp


def _seed_retriever(mock_retriever: MagicMock, docs: list[Document]) -> None:
    mock_retriever.chroma.similarity_search_with_score.return_value = [
        (d, 0.1 + 0.05 * i) for i, d in enumerate(docs)
    ]
    mock_retriever.bm25.get_relevant_documents.return_value = list(docs)


@pytest.mark.asyncio
async def test_answer_one_returns_not_found_when_retrieval_empty(
    engine: QAEngine, mock_retriever: MagicMock
) -> None:
    # Both retrievers return nothing → short-circuit to NOT_FOUND, never call LLM
    mock_retriever.chroma.similarity_search_with_score.return_value = []
    mock_retriever.bm25.get_relevant_documents.return_value = []

    result = await engine.answer_one("orphan question", mock_retriever)

    assert result.status == AnswerStatus.NOT_FOUND
    assert result.citations == []
    engine._llm.ainvoke.assert_not_called()


@pytest.mark.asyncio
async def test_answer_one_returns_not_found_when_llm_says_NOT_FOUND(
    engine: QAEngine, mock_retriever: MagicMock
) -> None:
    _seed_retriever(mock_retriever, [_fake_doc(0)])
    engine._llm.ainvoke = AsyncMock(return_value=_mock_response("STATUS: NOT_FOUND"))

    result = await engine.answer_one("A question with retrieved context", mock_retriever)

    assert result.status == AnswerStatus.NOT_FOUND
    assert result.citations == []
    engine._llm.ainvoke.assert_called_once()


@pytest.mark.asyncio
async def test_answer_one_returns_answered_with_citations(
    engine: QAEngine, mock_retriever: MagicMock
) -> None:
    _seed_retriever(mock_retriever, [_fake_doc(0), _fake_doc(1), _fake_doc(2)])
    engine._llm.ainvoke = AsyncMock(
        return_value=_mock_response("STATUS: ANSWERED\nThe answer is 42.")
    )

    result = await engine.answer_one("What is the meaning of life?", mock_retriever)

    assert result.status == AnswerStatus.ANSWERED
    assert result.answer == "The answer is 42."
    assert len(result.citations) == 3
    assert result.citations[0].source == "uploaded.pdf"
    assert result.citations[0].page == 1  # metadata page=0 → display page=1 (1-indexed)
    assert result.citations[1].page == 2
    assert result.citations[2].page == 3
    for c in result.citations:
        assert c.text  # non-empty snippet


@pytest.mark.asyncio
async def test_answer_one_handles_llm_timeout_gracefully(
    engine: QAEngine, mock_retriever: MagicMock
) -> None:
    _seed_retriever(mock_retriever, [_fake_doc(0)])
    engine._llm.ainvoke = AsyncMock(side_effect=asyncio.TimeoutError())

    result = await engine.answer_one("A question", mock_retriever)

    assert result.status == AnswerStatus.ERROR
    assert "time" in result.answer.lower()
    assert result.citations == []


@pytest.mark.asyncio
async def test_answer_batch_runs_in_parallel(
    engine: QAEngine, mock_retriever: MagicMock
) -> None:
    _seed_retriever(mock_retriever, [_fake_doc(0)])

    async def slow_invoke(messages: object) -> MagicMock:
        await asyncio.sleep(0.5)
        return _mock_response("Answer")

    engine._llm.ainvoke = AsyncMock(side_effect=slow_invoke)

    questions = [f"question {i}?" for i in range(5)]
    start = time.perf_counter()
    results = await engine.answer_batch(questions, mock_retriever)
    elapsed = time.perf_counter() - start

    assert len(results) == 5
    assert all(r.status == AnswerStatus.ANSWERED for r in results)
    # Serial baseline: 5 × 0.5 = 2.5s. Parallel: ~0.5s. CI overhead budget: <1.5s.
    assert elapsed < 1.5, f"expected parallel ~0.5s, got {elapsed:.2f}s"


@pytest.mark.asyncio
async def test_answer_batch_isolates_failures(
    engine: QAEngine, mock_retriever: MagicMock
) -> None:
    _seed_retriever(mock_retriever, [_fake_doc(0)])
    good = _mock_response("Answer")
    engine._llm.ainvoke = AsyncMock(
        side_effect=[good, good, RuntimeError("simulated downstream failure"), good, good]
    )

    questions = [f"q{i}" for i in range(5)]
    results = await engine.answer_batch(questions, mock_retriever)

    assert len(results) == 5
    error_count = sum(1 for r in results if r.status == AnswerStatus.ERROR)
    answered_count = sum(1 for r in results if r.status == AnswerStatus.ANSWERED)
    assert error_count == 1
    assert answered_count == 4
