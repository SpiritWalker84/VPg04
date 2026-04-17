"""Инструменты LangChain (@tool) для агента."""

from __future__ import annotations

import httpx
from langchain_core.tools import tool

_CAT_FACT_URL = "https://catfact.ninja/fact"
_DEFAULT_TIMEOUT = 15.0


@tool
def fetch_random_cat_fact() -> str:
    """
    Возвращает случайный факт о кошках с публичного API catfact.ninja.

    Используй, когда пользователю нужен entertaining факт о котах
    или когда явно запрошены данные с этого API.
    """

    with httpx.Client(timeout=_DEFAULT_TIMEOUT) as client:
        resp = client.get(_CAT_FACT_URL)
        resp.raise_for_status()
        data = resp.json()
    fact = data.get("fact")
    if not isinstance(fact, str) or not fact.strip():
        msg = "Ответ API не содержит поля fact"
        raise RuntimeError(msg)
    return fact.strip()


def list_default_tools() -> list:
    """Список инструментов по умолчанию для привязки к агенту."""

    return [fetch_random_cat_fact]
