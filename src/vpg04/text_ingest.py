"""Добавление произвольного текста в Weaviate: чанкинг, эмбеддинги, upsert."""

from __future__ import annotations

import hashlib
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from vpg04.embeddings import TextEmbeddingModel
from vpg04.weaviate_store import RagWeaviateStore


def ingest_plain_text(
    text: str,
    *,
    store: RagWeaviateStore,
    embedder: TextEmbeddingModel,
    chunk_size: int = 900,
    chunk_overlap: int = 120,
) -> int:
    """
    Режет текст на чанки, считает эмбеддинги и сохраняет в Weaviate.

    Идентификаторы объектов детерминированы по SHA-256 всего текста и индексу чанка;
    повторная отправка того же текста перезаписывает те же объекты.

    Параметры
    ---------
    text:
        Произвольный текст (например из ``/add_text`` в Telegram).
    store, embedder:
        Подключённые хранилище и модель эмбеддингов.

    Возвращает
    ----------
    int
        Число сохранённых чанков.
    """

    normalized = text.strip()
    if not normalized:
        msg = "Пустой текст — нечего сохранять."
        raise ValueError(msg)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = splitter.split_text(normalized)
    if not chunks:
        return 0

    vectors = embedder.encode_many(chunks)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    ns = uuid.NAMESPACE_URL
    source_tag = f"manual:text:{digest[:16]}"

    for i, (chunk_text, vec) in enumerate(zip(chunks, vectors, strict=True)):
        chunk_id = f"manual:{digest}:chunk:{i}"
        uid = str(uuid.uuid5(ns, f"vpg04:text:{digest}:chunk:{i}"))
        store.upsert_chunk(
            uuid_str=uid,
            text=chunk_text,
            vector=vec,
            source=source_tag,
            chunk_index=i,
            chunk_id=chunk_id,
        )

    return len(chunks)
