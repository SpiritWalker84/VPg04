"""Эмбеддинги через OpenAI-совместимый API (ProxyAPI: OPENAI_API_BASE, как в VPg02)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from openai import OpenAI

from vpg04.config import Settings


def _l2_normalize(vec: list[float]) -> list[float]:
    """Нормализация L2 для согласованности с косинусной метрикой в Weaviate."""

    n = math.sqrt(sum(x * x for x in vec))
    if n == 0:
        return vec
    return [x / n for x in vec]


class TextEmbeddingModel:
    """Клиент эмбеддингов: внешний HTTP API, без локальных моделей."""

    _BATCH_SIZE = 64

    def __init__(self, settings: Settings) -> None:
        base = settings.openai_api_base.rstrip("/")
        self._model = settings.openai_embedding_model
        self._vector_size = settings.embedding_dimension
        self._client = OpenAI(api_key=settings.openai_api_key, base_url=base)

    @property
    def vector_size(self) -> int:
        return self._vector_size

    def _encode_batch(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.embeddings.create(input=texts, model=self._model)
        ordered = sorted(resp.data, key=lambda d: d.index)
        out: list[list[float]] = []
        for item in ordered:
            emb = list(item.embedding)
            if len(emb) != self._vector_size:
                msg = (
                    f"Размерность эмбеддинга {len(emb)} ≠ EMBEDDING_DIMENSION={self._vector_size}. "
                    "Проверьте модель и переменную окружения."
                )
                raise RuntimeError(msg)
            out.append(_l2_normalize(emb))
        return out

    def encode_one(self, text: str) -> list[float]:
        return self._encode_batch([text])[0]

    def encode_many(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        lines = list(texts)
        merged: list[list[float]] = []
        for i in range(0, len(lines), self._BATCH_SIZE):
            chunk = lines[i : i + self._BATCH_SIZE]
            merged.extend(self._encode_batch(chunk))
        return merged
