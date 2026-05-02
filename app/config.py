from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_base_url: str | None = Field(default=None, alias="OPENAI_BASE_URL")
    chat_api_key: str | None = Field(default=None, alias="OPENAI_CHAT_API_KEY")
    chat_base_url: str | None = Field(default=None, alias="OPENAI_CHAT_BASE_URL")
    embedding_api_key: str | None = Field(default=None, alias="OPENAI_EMBEDDING_API_KEY")
    embedding_base_url: str | None = Field(default=None, alias="OPENAI_EMBEDDING_BASE_URL")
    pdf_path: Path = Field(default=Path("Ispolzovanie_metoda.pdf"), alias="PDF_PATH")

    chat_model: str = Field(default="gpt-4.1-mini", alias="OPENAI_CHAT_MODEL")
    embedding_provider: str = Field(default="openrouter", alias="EMBEDDING_PROVIDER")
    embedding_model: str = Field(
        default="nvidia/llama-nemotron-embed-vl-1b-v2:free",
        alias="OPENAI_EMBEDDING_MODEL",
    )

    chunk_size: int = Field(default=1000, ge=200, le=4000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, ge=0, le=1000, alias="CHUNK_OVERLAP")
    top_k: int = Field(default=4, ge=1, le=12, alias="TOP_K")
    candidate_k: int = Field(default=12, ge=1, le=40, alias="CANDIDATE_K")

    @property
    def resolved_chat_api_key(self) -> str | None:
        return self._strip_bearer(self.chat_api_key or self.openai_api_key)

    @property
    def resolved_chat_base_url(self) -> str | None:
        return self.chat_base_url or self.openai_base_url

    @property
    def resolved_embedding_api_key(self) -> str | None:
        return self._strip_bearer(self.embedding_api_key or self.chat_api_key or self.openai_api_key)

    @property
    def resolved_embedding_base_url(self) -> str | None:
        return self.embedding_base_url or self.chat_base_url or self.openai_base_url

    @staticmethod
    def _strip_bearer(value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if value.lower().startswith("bearer "):
            return value[7:].strip()
        return value


settings = Settings()
