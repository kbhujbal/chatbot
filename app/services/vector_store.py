"""In-memory hybrid retrieval: Chroma (dense embeddings) + BM25 (lexical) over the same chunked corpus."""

import asyncio
import uuid
from typing import NamedTuple

import openai
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.errors import RetrievalError
from app.logging_config import get_logger

logger = get_logger(__name__)


class HybridStore(NamedTuple):
    chroma: Chroma
    bm25: BM25Retriever
    chunks: list[Document]


class VectorStoreManager:
    def __init__(
        self,
        chunk_size: int,
        chunk_overlap: int,
        embedding_model_name: str,
    ) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._embedding_model_name = embedding_model_name
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""] # Priority splitting
        )
        settings = get_settings()
        self._retrieval_k = settings.RETRIEVAL_K
        self._embeddings = OpenAIEmbeddings(
            model=embedding_model_name,
            api_key=settings.OPENAI_API_KEY.get_secret_value(),
        )

    async def build_from_documents(self, docs: list[Document]) -> HybridStore:
        if not docs:
            raise RetrievalError("No documents to index")

        chunks = self._splitter.split_documents(docs)
        if not chunks:
            raise RetrievalError("Document produced no chunks after splitting")

        collection_name = f"qa-{uuid.uuid4().hex}"

        try:
            chroma: Chroma = await asyncio.to_thread(
                Chroma.from_documents,
                documents=chunks,
                embedding=self._embeddings,
                collection_name=collection_name,
                collection_metadata={"hnsw:space": "cosine"},
            )
        except asyncio.CancelledError:
            raise
        except (
            openai.APITimeoutError,
            openai.RateLimitError,
            openai.APIError,
        ) as e:
            logger.warning(
                "embedding_failed",
                error=str(e),
                error_type=type(e).__name__,
                collection=collection_name,
            )
            raise RetrievalError(f"Embedding service failed: {e}") from e

        bm25 = BM25Retriever.from_documents(chunks)
        bm25.k = self._retrieval_k

        logger.info(
            "vector_store_built",
            collection=collection_name,
            chunk_count=len(chunks),
            doc_count=len(docs),
            bm25_k=self._retrieval_k,
        )
        return HybridStore(chroma=chroma, bm25=bm25, chunks=chunks)
