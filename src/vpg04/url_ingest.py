"""Загрузка HTML по URL, извлечение текста, чанкинг и запись в Weaviate."""

from __future__ import annotations

import re
import uuid
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

from vpg04.embeddings import TextEmbeddingModel
from vpg04.weaviate_store import RagWeaviateStore

_DEFAULT_TIMEOUT = 30.0
_DEFAULT_UA = (
    "Mozilla/5.0 (compatible; VPg04-RAG/0.1; +https://github.com/) "
    "Python-httpx"
)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def html_to_text(html: str) -> str:
    """
    Удаляет script/style и возвращает видимый текст страницы.

    Параметры
    ---------
    html:
        Сырой HTML.
    """

    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    main = soup.find("article") or soup.find("main") or soup.body
    if main:
        text = main.get_text(separator="\n")
    else:
        text = soup.get_text(separator="\n")
    lines = (_normalize_ws(line) for line in text.splitlines())
    return _normalize_ws("\n".join(line for line in lines if line))


def fetch_url(url: str, *, timeout: float = _DEFAULT_TIMEOUT) -> tuple[str, str]:
    """
    Выполняет GET и возвращает (final_url, html).

    Исключения
    ----------
    httpx.HTTPError
        Сетевые ошибки и коды 4xx/5xx.
    ValueError
        Некорректная схема URL.
    """

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        msg = f"Ожидался http(s) URL, получено: {url!r}"
        raise ValueError(msg)
    headers = {"User-Agent": _DEFAULT_UA}
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        resp = client.get(url)
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "")
        if "html" not in ctype.lower() and "text" not in ctype.lower():
            # Некоторые серверы не отдают content-type; пробуем разобрать как HTML
            pass
        return str(resp.url), resp.text


def ingest_url(
    url: str,
    *,
    store: RagWeaviateStore,
    embedder: TextEmbeddingModel,
    chunk_size: int = 900,
    chunk_overlap: int = 120,
    timeout: float = _DEFAULT_TIMEOUT,
) -> int:
    """
    Парсит страницу, режет на чанки, считает эмбеддинги и сохраняет объекты в Weaviate.

    UUID объектов детерминированы (uuid5), повторный импорт того же URL
    перезаписывает те же чанки.

    Параметры
    ---------
    url:
        HTTP(S) ссылка на страницу.
    store, embedder:
        Подключённые хранилище и модель эмбеддингов.
    chunk_size, chunk_overlap:
        Параметры RecursiveCharacterTextSplitter.
    timeout:
        Таймаут HTTP.

    Возвращает
    ----------
    int
        Число сохранённых чанков.
    """

    final_url, html = fetch_url(url, timeout=timeout)
    text = html_to_text(html)
    if not text:
        msg = "После парсинга не осталось текста (пустая страница или не-HTML)."
        raise ValueError(msg)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = splitter.split_text(text)
    if not chunks:
        return 0

    vectors = embedder.encode_many(chunks)
    ns = uuid.NAMESPACE_URL
    source_tag = f"url:{final_url}"

    for i, (chunk_text, vec) in enumerate(zip(chunks, vectors, strict=True)):
        chunk_id = f"url:{final_url}:chunk:{i}"
        uid = str(uuid.uuid5(ns, f"vpg04:{final_url}:chunk:{i}"))
        store.upsert_chunk(
            uuid_str=uid,
            text=chunk_text,
            vector=vec,
            source=source_tag,
            chunk_index=i,
            chunk_id=chunk_id,
        )

    return len(chunks)
