"""Domain exception hierarchy. Services convert external library errors to these so routers see a stable surface."""


class QABotError(Exception):
    """Base class for all QA-bot domain errors. Catch this to handle any expected failure."""


class DocumentParseError(QABotError):
    """Raised when an uploaded document cannot be parsed (corrupt PDF, malformed JSON, unsupported type)."""


class RetrievalError(QABotError):
    """Raised when the vector store fails to ingest or query (embedding API failure, store init error)."""


class LLMError(QABotError):
    """Raised for LLM call failures: API errors, rate limits, malformed responses."""


class LLMTimeoutError(LLMError):
    """Raised when a single LLM call exceeds its per-question timeout budget."""
