"""RAG-агент: поиск в Weaviate; при слабом совпадении — ответ только от LLM (ProxyAPI)."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from vpg04.config import Settings
from vpg04.embeddings import TextEmbeddingModel
from vpg04.tools import list_default_tools
from vpg04.weaviate_store import RagWeaviateStore, SearchHit

_SYSTEM_RAG = """Ты помощник, отвечающий на русском языке.

Ниже могут быть фрагменты из личной базы знаний пользователя.
— Если они по сути отвечают на вопрос — опирайся на них и не противоречь им.
— Если фрагменты не про этот вопрос, неполные или бесполезны — ответь по общим знаниям, как обычный ассистент.

Запрещено отвечать отказом в духе «в фрагментах/контексте нет информации», «уточните вопрос» вместо ответа — нужно дать содержательный ответ по существу.
Ответ краткий."""

_SYSTEM_DIRECT = """Ты помощник, отвечающий на русском языке.
Отвечай кратко и по делу. Используй общие знания; не придумывай приватные сведения о человеке без оснований.
Не используй шаблоны про «нет данных в базе» — просто отвечай на вопрос."""


class RAGAgent:
    """
    Гибрид: ретривал по Weaviate + ответ LLM при достаточной релевантности;
    иначе — ответ только от модели (без шаблона «в контексте нет данных»).

    Порог релевантности задаётся ``Settings.rag_min_score`` (переменная ``RAG_MIN_SCORE``).
    """

    def __init__(
        self,
        settings: Settings,
        store: RagWeaviateStore,
        embedder: TextEmbeddingModel,
        *,
        retrieval_limit: int = 5,
    ) -> None:
        self._settings = settings
        self._store = store
        self._embedder = embedder
        self._limit = retrieval_limit
        self._min_score = settings.rag_min_score
        self._llm = ChatOpenAI(
            model=settings.openai_chat_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_api_base,
            temperature=0.2,
        )

    def retrieve(self, query: str) -> list[SearchHit]:
        """Возвращает топ релевантных чанков без генерации."""

        qv = self._embedder.encode_one(query)
        return self._store.search_similar(qv, limit=self._limit)

    @staticmethod
    def _format_context(hits: list[SearchHit]) -> str:
        parts: list[str] = []
        for i, h in enumerate(hits, start=1):
            src = h.source or "unknown"
            parts.append(f"[{i}] (источник: {src})\n{h.text}")
        return "\n\n---\n\n".join(parts) if parts else "(контекст пуст)"

    def _answer_direct(self, query: str) -> str:
        """Ответ только от LLM (общие знания), без принудительной опоры на пустую базу."""

        messages = [
            SystemMessage(content=_SYSTEM_DIRECT),
            HumanMessage(content=query),
        ]
        resp = self._llm.invoke(messages)
        return str(resp.content).strip()

    def answer(self, query: str) -> str:
        """
        Если в Weaviate есть достаточно релевантные чанки — RAG по контексту.
        Иначе — ответ модели ProxyAPI без «в базе нет информации».
        """

        hits = self.retrieve(query)
        best = hits[0].score if hits else 0.0
        if not hits or best < self._min_score:
            return self._answer_direct(query)

        context = self._format_context(hits)
        messages = [
            SystemMessage(content=_SYSTEM_RAG),
            HumanMessage(
                content=(
                    f"Фрагменты из базы (могут быть не по теме вопроса):\n{context}\n\n"
                    f"Вопрос: {query}\n\n"
                    "Если фрагменты не помогают — ответь по общим знаниям, без фраз про отсутствие данных в базе."
                ),
            ),
        ]
        resp = self._llm.invoke(messages)
        return str(resp.content).strip()

    def get_tool_definitions(self):
        """Инструменты для будущего агента с вызовом API (список BaseTool)."""

        return list_default_tools()
