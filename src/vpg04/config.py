"""Загрузка конфигурации из окружения (.env в разработке)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Настройки: ProxyAPI / OpenAI-совместимый API, Weaviate Cloud (как в VPg02)."""

    openai_api_key: str
    openai_api_base: str
    openai_embedding_model: str
    openai_chat_model: str
    embedding_dimension: int
    weaviate_url: str
    weaviate_api_key: str
    weaviate_collection_name: str
    telegram_bot_token: str
    rag_min_score: float

    @staticmethod
    def from_env() -> Settings:
        """Читает переменные окружения после load_dotenv()."""

        # OPENAI_API_BASE — как в VPg02; OPENAI_BASE_URL — запасной ключ для совместимости
        base_raw = (
            os.environ.get("OPENAI_API_BASE", "").strip()
            or os.environ.get("OPENAI_BASE_URL", "").strip()
        )
        base_url = (base_raw or "https://api.proxyapi.ru/openai/v1").rstrip("/")
        emb = (
            os.environ.get("OPENAI_EMBEDDING_MODEL", "").strip()
            or os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small").strip()
        )
        chat = (
            os.environ.get("OPENAI_CHAT_MODEL", "").strip()
            or os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
        )
        return Settings(
            openai_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
            openai_api_base=base_url,
            openai_embedding_model=emb,
            openai_chat_model=chat,
            embedding_dimension=int(os.environ.get("EMBEDDING_DIMENSION", "1536")),
            weaviate_url=os.environ.get("WEAVIATE_URL", "").strip().rstrip("/"),
            weaviate_api_key=os.environ.get("WEAVIATE_API_KEY", "").strip(),
            weaviate_collection_name=os.environ.get("WEAVIATE_COLLECTION_NAME", "RagChunk").strip(),
            telegram_bot_token=os.environ.get("TELEGRAM_BOT_TOKEN", "").strip(),
            rag_min_score=float(os.environ.get("RAG_MIN_SCORE", "0.4")),
        )

    def require_openai(self) -> None:
        """Проверяет наличие ключа для эмбеддингов и чата (ProxyAPI / OpenAI-compatible)."""

        if not self.openai_api_key:
            msg = "Задайте OPENAI_API_KEY в окружении или в файле .env"
            raise RuntimeError(msg)

    def require_weaviate(self) -> None:
        """Проверяет параметры Weaviate Cloud."""

        if not self.weaviate_url or not self.weaviate_api_key:
            msg = "Задайте WEAVIATE_URL и WEAVIATE_API_KEY в окружении или в файле .env"
            raise RuntimeError(msg)

    def require_telegram_bot(self) -> None:
        """Проверяет токен Telegram Bot API."""

        if not self.telegram_bot_token:
            msg = "Задайте TELEGRAM_BOT_TOKEN в окружении или в файле .env"
            raise RuntimeError(msg)


def load_settings(*, env_file: str | None = ".env") -> Settings:
    """
    Загружает .env (если файл есть) и возвращает Settings.

    Параметры
    ---------
    env_file:
        Путь к .env; если None — только os.environ.
    """

    if env_file:
        load_dotenv(env_file)
    return Settings.from_env()
