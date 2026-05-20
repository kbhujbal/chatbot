"""POST /api/qa: validates uploads, builds a per-request vector store, fans out questions in parallel."""

import asyncio
import time
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.config import Settings, get_settings
from app.logging_config import get_logger
from app.models.schemas import QAResponse
from app.services import document_loader
from app.services.qa_engine import QAEngine
from app.services.vector_store import VectorStoreManager

router = APIRouter()
logger = get_logger(__name__)

PDF_MAGIC = b"%PDF-"
WHOLE_REQUEST_TIMEOUT_SEC = 120
EMBEDDING_MODEL = "text-embedding-3-small"
READ_CHUNK_BYTES = 64 * 1024


@router.post("/qa", response_model=QAResponse)
async def post_qa(
    document: Annotated[UploadFile, File(description="PDF or JSON document to query")],
    questions: Annotated[UploadFile, File(description="JSON file with the list of questions")],
    settings: Annotated[Settings, Depends(get_settings)],
) -> QAResponse:
    start = time.perf_counter()

    doc_type = _require_doc_type(document)
    _require_questions_type(questions)

    doc_bytes = await _read_bounded(document, settings.MAX_DOC_BYTES, "document")
    questions_bytes = await _read_bounded(questions, settings.MAX_DOC_BYTES, "questions")

    if doc_type == "pdf" and not doc_bytes.startswith(PDF_MAGIC):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Document does not look like a valid PDF (missing %PDF- header)",
        )

    question_list = await document_loader.load_questions(questions_bytes)
    if len(question_list) > settings.MAX_QUESTIONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Too many questions: got {len(question_list)}, "
                f"max allowed is {settings.MAX_QUESTIONS}"
            ),
        )

    logger.info(
        "qa_request_started",
        doc_type=doc_type,
        doc_bytes=len(doc_bytes),
        num_questions=len(question_list),
    )

    try:
        async with asyncio.timeout(WHOLE_REQUEST_TIMEOUT_SEC):
            if doc_type == "pdf":
                docs = await document_loader.load_pdf(doc_bytes)
            else:
                docs = await document_loader.load_json(doc_bytes)

            vsm = VectorStoreManager(
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
                embedding_model_name=EMBEDDING_MODEL,
            )
            store = await vsm.build_from_documents(docs)
            engine = QAEngine(settings)
            results = await engine.answer_batch(question_list, store)
    except asyncio.CancelledError:
        raise
    except TimeoutError as e:
        logger.warning(
            "qa_request_timeout",
            timeout_sec=WHOLE_REQUEST_TIMEOUT_SEC,
            num_questions=len(question_list),
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Request exceeded the allowed processing time",
        ) from e

    processing_ms = int((time.perf_counter() - start) * 1000)
    return QAResponse(
        results=results,
        metadata={
            "num_questions": len(question_list),
            "doc_type": doc_type,
            "processing_time_ms": processing_ms,
            "model": settings.MODEL_NAME,
        },
    )


def _require_doc_type(upload: UploadFile) -> str:
    ctype = _content_type(upload)
    if ctype == "application/pdf":
        return "pdf"
    if ctype == "application/json":
        return "json"
    raise HTTPException(
        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        detail=(
            f"Unsupported document content-type: {ctype or 'missing'}. "
            "Expected application/pdf or application/json."
        ),
    )


def _require_questions_type(upload: UploadFile) -> None:
    ctype = _content_type(upload)
    if ctype != "application/json":
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported questions content-type: {ctype or 'missing'}. "
                "Expected application/json."
            ),
        )


def _content_type(upload: UploadFile) -> str:
    return (upload.content_type or "").lower().split(";", 1)[0].strip()


async def _read_bounded(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=(
                    f"{label} exceeds maximum size of "
                    f"{max_bytes // (1024 * 1024)} MB"
                ),
            )
        chunks.append(chunk)
    return b"".join(chunks)
