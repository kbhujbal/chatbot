"""Pydantic schemas and the AnswerStatus enum for the QA API."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    NOT_FOUND = "not_found"
    ERROR = "error"


class QuestionInput(BaseModel):
    questions: list[str]


class Citation(BaseModel):
    text: str
    source: str
    page: int | None = None


class QAResult(BaseModel):
    question: str
    answer: str
    status: AnswerStatus
    citations: list[Citation] = Field(default_factory=list)


class QAResponse(BaseModel):
    results: list[QAResult]
    metadata: dict[str, Any]
