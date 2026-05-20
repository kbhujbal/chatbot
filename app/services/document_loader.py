"""PDF and JSON document loaders plus the questions-file parser."""

import asyncio
import json
import os
import tempfile
from json import JSONDecodeError

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from pypdf.errors import EmptyFileError, PdfReadError, PdfStreamError

from app.errors import DocumentParseError
from app.logging_config import get_logger

logger = get_logger(__name__)


async def load_pdf(file_bytes: bytes) -> list[Document]:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    try:
        tmp.write(file_bytes)
        tmp.close()
        loader = PyPDFLoader(tmp.name)
        try:
            docs: list[Document] = await asyncio.to_thread(loader.load)
        except (PdfReadError, EmptyFileError, PdfStreamError, ValueError) as e:
            logger.warning(
                "pdf_parse_failed",
                error=str(e),
                error_type=type(e).__name__,
            )
            raise DocumentParseError(f"Could not parse PDF: {e}") from e
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass

    if not docs:
        raise DocumentParseError("PDF contained no extractable text")

    for doc in docs:
        doc.metadata["source"] = "uploaded.pdf"

    logger.info("pdf_loaded", page_count=len(docs))
    return docs


async def load_json(file_bytes: bytes) -> list[Document]:
    parsed = await asyncio.to_thread(_parse_json_bytes, file_bytes, "document")

    docs: list[Document] = []
    if isinstance(parsed, list):
        for idx, item in enumerate(parsed):
            content = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
            docs.append(
                Document(
                    page_content=content,
                    metadata={"source": "uploaded.json", "index": idx},
                )
            )
    elif isinstance(parsed, dict):
        docs.append(
            Document(
                page_content=json.dumps(parsed, ensure_ascii=False),
                metadata={"source": "uploaded.json"},
            )
        )
    elif isinstance(parsed, str):
        docs.append(
            Document(
                page_content=parsed,
                metadata={"source": "uploaded.json"},
            )
        )
    else:
        raise DocumentParseError(
            f"Unsupported JSON root type: {type(parsed).__name__}"
        )

    if not docs:
        raise DocumentParseError("JSON document was empty")

    logger.info("json_loaded", doc_count=len(docs))
    return docs


async def load_questions(file_bytes: bytes) -> list[str]:
    parsed = await asyncio.to_thread(_parse_json_bytes, file_bytes, "questions")

    if isinstance(parsed, dict) and "questions" in parsed:
        candidates = parsed["questions"]
    elif isinstance(parsed, list):
        candidates = parsed
    elif isinstance(parsed, dict):
        candidates = list(parsed.values())
    else:
        raise DocumentParseError(
            "Questions must be a list, a dict with a 'questions' key, or a dict of strings"
        )

    if not isinstance(candidates, list):
        raise DocumentParseError("Questions must be a list of strings")

    questions: list[str] = []
    for idx, item in enumerate(candidates):
        if not isinstance(item, str):
            raise DocumentParseError(
                f"Question at index {idx} is not a string (got {type(item).__name__})"
            )
        stripped = item.strip()
        if not stripped:
            raise DocumentParseError(f"Question at index {idx} is empty")
        questions.append(stripped)

    if not questions:
        raise DocumentParseError("Questions file contained no questions")

    logger.info("questions_loaded", question_count=len(questions))
    return questions


def _parse_json_bytes(file_bytes: bytes, kind: str) -> object:
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError as e:
        logger.warning("json_decode_failed", kind=kind, stage="utf-8", error=str(e))
        raise DocumentParseError(f"{kind} file is not valid UTF-8") from e

    try:
        return json.loads(text)
    except JSONDecodeError as e:
        logger.warning("json_decode_failed", kind=kind, stage="json", error=e.msg)
        raise DocumentParseError(f"{kind} file is not valid JSON: {e.msg}") from e
