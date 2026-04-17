"""
Хранилище чанков RAG в Weaviate Cloud: self-provided векторы, поиск near_vector.

Схема и приёмы согласованы с учебным проектом VPg02 (WeaviateSemanticStore).
"""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass
from typing import Sequence

import weaviate
from weaviate.classes.config import Configure, DataType, Property, VectorDistances
from weaviate.classes.init import Auth
from weaviate.classes.query import MetadataQuery
from weaviate.config import AdditionalConfig, Timeout

# Ошибка при дублировании UUID (формулировки могут отличаться по версии клиента)
_DUP_PATTERN = re.compile(
    r"already\s+exists|409|duplicate|unique|conflict",
    re.IGNORECASE,
)


def _additional_config_from_env() -> AdditionalConfig:
    """
    Таймауты и trust_env для клиента Weaviate.

    На медленных или фильтруемых каналах увеличьте WEAVIATE_INIT_TIMEOUT; при использовании
    HTTP(S)_PROXY задайте WEAVIATE_TRUST_ENV=true (см. README).
    """

    init_s = float(os.environ.get("WEAVIATE_INIT_TIMEOUT", "60"))
    trust = os.environ.get("WEAVIATE_TRUST_ENV", "").strip().lower() in ("1", "true", "yes")
    return AdditionalConfig(
        timeout=Timeout(init=init_s, query=60, insert=120),
        trust_env=trust,
    )


@dataclass(frozen=True)
class SearchHit:
    """Один результат семантического поиска."""

    point_id: str
    score: float
    chunk_id: str | None
    text: str
    source: str


class RagWeaviateStore:
    """
    Подключение к Weaviate Cloud: коллекция с self-provided векторами.

    Все документы хранятся с ``scope=global``, ``user_id=0`` (общий корпус).
    """

    def __init__(
        self,
        *,
        cluster_url: str,
        api_key: str,
        collection_name: str,
        vector_size: int,
    ) -> None:
        self._url = cluster_url.rstrip("/")
        self._api_key = api_key
        self._collection = collection_name
        self._vector_size = vector_size
        self._client: object | None = None

    def _connect(self) -> object:
        if self._client is None:
            self._client = weaviate.connect_to_weaviate_cloud(
                cluster_url=self._url,
                auth_credentials=Auth.api_key(self._api_key),
                additional_config=_additional_config_from_env(),
                skip_init_checks=True,
            )
        return self._client

    def close(self) -> None:
        """Закрывает соединение."""

        if self._client is not None:
            self._client.close()
            self._client = None

    def ensure_collection_exists(self) -> None:
        """Создаёт коллекцию, если её ещё нет."""

        client = self._connect()
        if not client.collections.exists(self._collection):
            self._create_schema(client)

    def _create_schema(self, client: object) -> None:
        client.collections.create(
            name=self._collection,
            vector_config=Configure.Vectors.self_provided(
                vector_index_config=Configure.VectorIndex.hnsw(
                    distance_metric=VectorDistances.COSINE,
                ),
            ),
            properties=[
                Property(name="text", data_type=DataType.TEXT),
                Property(name="phrase_id", data_type=DataType.TEXT),
                Property(name="source", data_type=DataType.TEXT),
                Property(name="chunk_index", data_type=DataType.INT),
                Property(name="scope", data_type=DataType.TEXT),
                Property(name="user_id", data_type=DataType.INT),
            ],
        )

    @staticmethod
    def _insert_or_replace(
        col: object,
        uid: str,
        properties: dict[str, object],
        vector: list[float],
    ) -> None:
        data_api = col.data
        try:
            data_api.insert(
                uuid=uid,
                properties=properties,
                vector=vector,
            )
        except Exception as exc:  # noqa: BLE001
            if not _DUP_PATTERN.search(str(exc)):
                raise
            if hasattr(data_api, "replace"):
                data_api.replace(
                    uuid=uid,
                    properties=properties,
                    vector=vector,
                )
            elif hasattr(data_api, "delete_by_id"):
                data_api.delete_by_id(uid)
                data_api.insert(
                    uuid=uid,
                    properties=properties,
                    vector=vector,
                )
            else:
                raise

    def upsert_chunk(
        self,
        *,
        uuid_str: str,
        text: str,
        vector: Sequence[float],
        source: str,
        chunk_index: int,
        chunk_id: str,
    ) -> None:
        """Добавляет или обновляет один чанк."""

        if len(vector) != self._vector_size:
            msg = f"Размерность вектора {len(vector)} ≠ {self._vector_size}"
            raise ValueError(msg)
        client = self._connect()
        col = client.collections.get(self._collection)
        props = {
            "text": text,
            "phrase_id": chunk_id,
            "source": source,
            "chunk_index": chunk_index,
            "scope": "global",
            "user_id": 0,
        }
        self._insert_or_replace(col, uuid_str, props, list(vector))

    def search_similar(
        self,
        query_vector: Sequence[float],
        *,
        limit: int = 5,
    ) -> list[SearchHit]:
        """Семантический поиск по вектору запроса (глобальный корпус)."""

        client = self._connect()
        col = client.collections.get(self._collection)
        vec = list(query_vector)
        meta_q = MetadataQuery(certainty=True, distance=True)
        rp = ("text", "phrase_id", "source", "chunk_index", "scope", "user_id")
        resp = col.query.near_vector(
            near_vector=vec,
            limit=limit,
            return_metadata=meta_q,
            return_properties=list(rp),
        )
        return _objects_to_search_hits(resp.objects)


def _objects_to_search_hits(objects: Sequence[object]) -> list[SearchHit]:
    result: list[SearchHit] = []
    for obj in objects:
        meta = obj.metadata
        score = _score_from_metadata(meta)
        props = obj.properties
        if props is None:
            props = {}
        elif not isinstance(props, dict):
            try:
                props = dict(props)
            except Exception:
                props = {}
        cid = props.get("phrase_id")
        if cid is not None:
            cid = str(cid)
        result.append(
            SearchHit(
                point_id=str(obj.uuid),
                score=score,
                chunk_id=cid,
                text=str(props.get("text", "")),
                source=str(props.get("source", "")),
            )
        )
    return result


def _score_from_metadata(meta: object) -> float:
    """Выше score = релевантнее."""

    if meta is None:
        return 0.0
    cert = getattr(meta, "certainty", None)
    if cert is not None:
        return float(cert)
    dist = getattr(meta, "distance", None)
    if dist is not None:
        return max(0.0, 1.0 - float(dist))
    return 0.0
