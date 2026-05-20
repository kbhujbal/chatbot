"""Application configuration loaded from environment via pydantic-settings."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),
    )

    OPENAI_API_KEY: SecretStr

    MAX_DOC_BYTES: int = 10 * 1024 * 1024
    MAX_QUESTIONS: int = 50
    LLM_TIMEOUT_SEC: int = 30
    CHUNK_SIZE: int = 2000      #1000
    CHUNK_OVERLAP: int = 300      #150
    RETRIEVAL_K: int = 10       #4
    SIMILARITY_THRESHOLD: float = 0.1       #0.3
    MODEL_NAME: str = "gpt-4o-mini"


@lru_cache
def get_settings() -> Settings:
    return Settings()
