"""
Telegram-интерфейс для RAG-агента: long polling, /add_text, /add_url, /search, /cat.

Запуск: ``python -m vpg04.telegram_bot`` (после ``pip install -e .``) или из Docker.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys

from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from vpg04.config import load_settings
from vpg04.embeddings import TextEmbeddingModel
from vpg04.rag_agent import RAGAgent
from vpg04.tools import fetch_random_cat_fact
from vpg04.text_ingest import ingest_plain_text
from vpg04.url_ingest import ingest_url
from vpg04.weaviate_store import RagWeaviateStore

logger = logging.getLogger(__name__)

_TELEGRAM_MAX = 4096


def _chunks(text: str, size: int = _TELEGRAM_MAX - 50) -> list[str]:
    """Разбивает длинный текст на части для лимита Telegram."""

    if len(text) <= _TELEGRAM_MAX:
        return [text]
    parts: list[str] = []
    for i in range(0, len(text), size):
        parts.append(text[i : i + size])
    return parts


async def _send_long(chat, text: str) -> None:
    for part in _chunks(text):
        await chat.send_message(part)


async def cmd_start(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
    """Справка по командам."""

    if update.effective_chat is None:
        return
    await update.effective_chat.send_message(
        "Привет! Я RAG-бот на Weaviate.\n\n"
        "• Любое текстовое сообщение — ответ по базе знаний (семантический поиск + LLM).\n"
        "• `/add_text …` — добавить произвольный текст в векторную базу (чанки + эмбеддинги).\n"
        "• `/add_url https://…` — скачать страницу, разбить на чанки и сохранить в векторную базу.\n"
        "• `/search запрос` — сырой топ совпадений из Weaviate (score, источник).\n"
        "• `/cat` — случайный факт о котах (открытый API catfact.ninja).\n"
        "• `/help` — это сообщение."
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Дублирует /start."""

    await cmd_start(update, context)


async def cmd_add_url(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Ингест URL в Weaviate."""

    if update.effective_chat is None:
        return
    url = " ".join(context.args).strip() if context.args else ""
    if not url:
        await update.effective_chat.send_message("Использование: /add_url https://example.com/page")
        return

    store: RagWeaviateStore = context.bot_data["store"]
    embedder: TextEmbeddingModel = context.bot_data["embedder"]

    await update.effective_chat.send_chat_action(action="typing")
    try:
        n = await asyncio.to_thread(ingest_url, url, store=store, embedder=embedder)
    except Exception as exc:
        logger.exception("ingest_url: %s", exc)
        await update.effective_chat.send_message(f"Не удалось обработать URL: {exc!s}")
        return
    await update.effective_chat.send_message(f"Готово. Сохранено чанков: {n}")


async def cmd_add_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Сохраняет произвольный текст в Weaviate."""

    if update.effective_chat is None or update.message is None:
        return
    # Хвост после /add_text[@bot], с переносами строк; не только context.args (там режутся пробелы грубо).
    full = (update.message.text or "").strip()
    m = re.match(r"^/add_text(?:@\w+)?\s*(.*)$", full, re.DOTALL | re.IGNORECASE)
    raw = (m.group(1) if m else "").strip()
    if not raw:
        await update.effective_chat.send_message(
            "Использование: `/add_text ваш текст одним сообщением`\n"
            "Длинный текст можно вставить сразу после команды (до лимита Telegram).",
        )
        return

    store: RagWeaviateStore = context.bot_data["store"]
    embedder: TextEmbeddingModel = context.bot_data["embedder"]

    await update.effective_chat.send_chat_action(action="typing")
    try:
        n = await asyncio.to_thread(ingest_plain_text, raw, store=store, embedder=embedder)
    except Exception as exc:
        logger.exception("ingest_plain_text: %s", exc)
        await update.effective_chat.send_message(f"Не удалось сохранить текст: {exc!s}")
        return
    await update.effective_chat.send_message(f"Готово. В базу записано чанков: {n}")


async def cmd_search(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Показывает сырой топ из Weaviate."""

    if update.effective_chat is None:
        return
    query = " ".join(context.args).strip() if context.args else ""
    if not query:
        await update.effective_chat.send_message("Использование: /search ваш запрос")
        return

    agent: RAGAgent = context.bot_data["agent"]
    await update.effective_chat.send_chat_action(action="typing")
    try:
        hits = await asyncio.to_thread(agent.retrieve, query)
    except Exception as exc:
        logger.exception("retrieve: %s", exc)
        await update.effective_chat.send_message(f"Ошибка поиска: {exc!s}")
        return

    lines = [f"Запрос: {query}\n"]
    if not hits:
        lines.append("(пусто — в базе нет подходящих чанков или она пуста)")
    for rank, h in enumerate(hits, start=1):
        lines.append(
            f"{rank}. score={h.score:.4f} | {h.source}\n"
            f"   {h.text[:500]}{'…' if len(h.text) > 500 else ''}\n"
        )
    await _send_long(update.effective_chat, "\n".join(lines))


async def cmd_cat(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
    """GET к catfact.ninja через @tool."""

    if update.effective_chat is None:
        return
    await update.effective_chat.send_chat_action(action="typing")
    try:
        fact = await asyncio.to_thread(lambda: fetch_random_cat_fact.invoke({}))
    except Exception as exc:
        logger.exception("cat fact: %s", exc)
        await update.effective_chat.send_message(f"Ошибка API: {exc!s}")
        return
    await update.effective_chat.send_message(f"Факт о котах: {fact}")


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обычное сообщение → RAG."""

    if update.message is None or not update.message.text or update.effective_chat is None:
        return
    agent: RAGAgent = context.bot_data["agent"]
    await update.effective_chat.send_chat_action(action="typing")
    try:
        answer = await asyncio.to_thread(agent.answer, update.message.text.strip())
    except Exception as exc:
        logger.exception("answer: %s", exc)
        await update.message.reply_text(f"Ошибка: {exc!s}")
        return
    await _send_long(update.effective_chat, answer)


def main() -> None:
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
        stream=sys.stdout,
    )

    settings = load_settings()
    settings.require_openai()
    settings.require_weaviate()
    settings.require_telegram_bot()

    embedder = TextEmbeddingModel(settings)
    store = RagWeaviateStore(
        cluster_url=settings.weaviate_url,
        api_key=settings.weaviate_api_key,
        collection_name=settings.weaviate_collection_name,
        vector_size=embedder.vector_size,
    )
    store.ensure_collection_exists()
    agent = RAGAgent(settings, store, embedder)

    application = (
        Application.builder()
        .token(settings.telegram_bot_token)
        .concurrent_updates(True)
        .build()
    )
    application.bot_data["settings"] = settings
    application.bot_data["store"] = store
    application.bot_data["embedder"] = embedder
    application.bot_data["agent"] = agent

    application.add_handler(CommandHandler("start", cmd_start))
    application.add_handler(CommandHandler("help", cmd_help))
    application.add_handler(CommandHandler("add_url", cmd_add_url))
    application.add_handler(CommandHandler("add_text", cmd_add_text))
    application.add_handler(CommandHandler("search", cmd_search))
    application.add_handler(CommandHandler("cat", cmd_cat))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))

    logger.info("Запуск long polling…")
    try:
        application.run_polling(allowed_updates=Update.ALL_TYPES)
    finally:
        store.close()
        logger.info("Соединение с Weaviate закрыто.")


if __name__ == "__main__":
    main()
