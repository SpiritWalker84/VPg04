"""
Точка входа: проверка интеграции с Weaviate, опционально ингест URL и демо @tool.

Запуск из корня репозитория: ``python main.py`` (нужен файл .env).
"""

from __future__ import annotations

import argparse
import os
import uuid

from vpg04.config import load_settings
from vpg04.embeddings import TextEmbeddingModel
from vpg04.rag_agent import RAGAgent
from vpg04.tools import fetch_random_cat_fact
from vpg04.url_ingest import ingest_url
from vpg04.weaviate_store import RagWeaviateStore


def _disable_langsmith_by_default() -> None:
    """Отключает трейсинг LangSmith, если пользователь не задал явно."""

    os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")


def run_integration_test(
    store: RagWeaviateStore,
    embedder: TextEmbeddingModel,
) -> None:
    """
    Вставляет тестовый чанк и выполняет семантический поиск.

    Печатает результаты в stdout.
    """

    test_text = (
        "Тестовая запись интеграции VPg04: векторное хранилище Weaviate "
        "и семантический поиск по эмбеддингам."
    )
    vec = embedder.encode_one(test_text)
    uid = str(uuid.uuid5(uuid.NAMESPACE_URL, "vpg04:integration:test:0"))
    store.upsert_chunk(
        uuid_str=uid,
        text=test_text,
        vector=vec,
        source="test:integration",
        chunk_index=0,
        chunk_id="integration_test_0",
    )

    query = "Где хранятся векторы и как устроен поиск?"
    qv = embedder.encode_one(query)
    hits = store.search_similar(qv, limit=3)

    print("[OK] Подключение к Weaviate и upsert тестового чанка выполнены.")
    print(f"Запрос проверки: {query!r}")
    print(f"Найдено фрагментов: {len(hits)}")
    for h in hits:
        print(f"  score={h.score:.4f} source={h.source!r} text[:80]={h.text[:80]!r}...")


def main() -> None:
    _disable_langsmith_by_default()

    parser = argparse.ArgumentParser(description="VPg04 RAG + Weaviate")
    parser.add_argument(
        "--ingest-url",
        metavar="URL",
        help="Загрузить страницу, разбить на чанки и записать в Weaviate",
    )
    parser.add_argument(
        "--ask",
        metavar="TEXT",
        help="Вопрос к RAG (использует LLM и контекст из базы)",
    )
    parser.add_argument(
        "--skip-integration",
        action="store_true",
        help="Не выполнять тест upsert+search (только --ingest-url / --ask / демо tool)",
    )
    args = parser.parse_args()

    settings = load_settings()
    settings.require_openai()
    settings.require_weaviate()

    embedder = TextEmbeddingModel(settings)
    store = RagWeaviateStore(
        cluster_url=settings.weaviate_url,
        api_key=settings.weaviate_api_key,
        collection_name=settings.weaviate_collection_name,
        vector_size=embedder.vector_size,
    )

    try:
        store.ensure_collection_exists()

        if not args.skip_integration:
            run_integration_test(store, embedder)

        if args.ingest_url:
            n = ingest_url(args.ingest_url, store=store, embedder=embedder)
            print(f"[OK] URL обработан, сохранено чанков: {n}")

        if args.ask:
            agent = RAGAgent(settings, store, embedder)
            answer = agent.answer(args.ask)
            print("[Ответ RAG]")
            print(answer)

        # Демонстрация реального GET из @tool (открытый API catfact.ninja)
        fact = fetch_random_cat_fact.invoke({})
        print("[Инструмент fetch_random_cat_fact]")
        print(fact)
    finally:
        store.close()


if __name__ == "__main__":
    main()
