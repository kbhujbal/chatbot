"""FastAPI app: lifespan, middleware (CORS + request_id), routers, and sanitized global exception handlers."""

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import get_settings
from app.errors import DocumentParseError, LLMError, QABotError, RetrievalError
from app.logging_config import configure_logging, get_logger
from app.routers import qa as qa_router

APP_VERSION = "0.1.0"
FRONTEND_PATH = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings = get_settings()
    log = get_logger("app.startup")
    log.info(
        "app_starting",
        version=APP_VERSION,
        model=settings.MODEL_NAME,
        max_doc_bytes=settings.MAX_DOC_BYTES,
        max_questions=settings.MAX_QUESTIONS,
        llm_timeout_sec=settings.LLM_TIMEOUT_SEC,
        retrieval_k=settings.RETRIEVAL_K,
        similarity_threshold=settings.SIMILARITY_THRESHOLD,
    )
    yield
    log.info("app_stopping")


app = FastAPI(title="QA Bot", version=APP_VERSION, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://localhost:5173"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    request.state.request_id = request_id
    structlog.contextvars.bind_contextvars(request_id=request_id)
    try:
        response = await call_next(request)
    finally:
        structlog.contextvars.unbind_contextvars("request_id")
    response.headers["X-Request-ID"] = request_id
    return response


app.include_router(qa_router.router, prefix="/api")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
async def root() -> FileResponse:
    return FileResponse(FRONTEND_PATH, media_type="text/html")


logger = get_logger("app.errors")


def _error_response(request: Request, status_code: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": message,
            "request_id": getattr(request.state, "request_id", "unknown"),
        },
    )


@app.exception_handler(DocumentParseError)
async def handle_document_parse_error(
    request: Request, exc: DocumentParseError
) -> JSONResponse:
    logger.info("document_parse_error", error=str(exc))
    return _error_response(request, 422, str(exc))


@app.exception_handler(RetrievalError)
async def handle_retrieval_error(
    request: Request, exc: RetrievalError
) -> JSONResponse:
    logger.warning("retrieval_error", error=str(exc))
    return _error_response(request, 503, "Retrieval service unavailable")


@app.exception_handler(LLMError)
async def handle_llm_error(request: Request, exc: LLMError) -> JSONResponse:
    logger.warning("llm_error", error=str(exc), error_type=type(exc).__name__)
    return _error_response(request, 502, "LLM service error")


@app.exception_handler(QABotError)
async def handle_qabot_error(request: Request, exc: QABotError) -> JSONResponse:
    logger.error(
        "unhandled_domain_error",
        error=str(exc),
        error_type=type(exc).__name__,
        exc_info=True,
    )
    return _error_response(request, 500, "Internal server error")


@app.exception_handler(RequestValidationError)
async def handle_validation_error(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    logger.info("request_validation_error", errors=exc.errors())
    return _error_response(request, 422, "Invalid request")


@app.exception_handler(StarletteHTTPException)
async def handle_http_exception(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    if exc.status_code >= 500:
        logger.error("http_5xx", status_code=exc.status_code, detail=str(exc.detail))
        return _error_response(request, exc.status_code, "Internal server error")
    return _error_response(request, exc.status_code, str(exc.detail))


@app.exception_handler(Exception)
async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "unexpected_error",
        error=str(exc),
        error_type=type(exc).__name__,
        exc_info=True,
    )
    return _error_response(request, 500, "Internal server error")
