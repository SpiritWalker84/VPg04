# VPg04: RAG + Weaviate + Telegram (ProxyAPI)

## Краткое описание

**Что делает.** Учебный **RAG-агент**: эмбеддинги через **OpenAI-совместимый API** ([ProxyAPI](https://proxyapi.ru/docs/overview)), хранение и поиск в **[Weaviate Cloud](https://console.weaviate.cloud/)**, ингест **страниц по URL** (парсинг HTML, чанки, векторы) и **произвольного текста** (`/add_text`), инструмент **`@tool`** с реальным GET к [catfact.ninja](https://catfact.ninja/). **Telegram-бот** (long polling): обычное сообщение — **гибридный** ответ (база + LLM или только LLM), см. [ниже](#hybrid-rag-llm). Команды `/add_text`, `/add_url`, `/search`, `/cat`. В корне **`main.py`** — CLI: тест интеграции с Weaviate, опции `--ingest-url` / `--ask`, демо cat fact.

**Как запускать.** `cp .env.example .env`, задать `WEAVIATE_URL`, `WEAVIATE_API_KEY`, `TELEGRAM_BOT_TOKEN`, `OPENAI_API_KEY` (см. комментарии в примере). Затем `docker compose up -d --build`. Логи: `docker compose logs -f bot`. Остановка: `docker compose down`.

Исходящие запросы к **Telegram Bot API**, к ProxyAPI и к **Weaviate** идут по **HTTPS**. Входящий HTTP/TLS-сервер приложение **не поднимает** — бот работает через **long polling**.

**Ограничения:** стабильность канала до `api.telegram.org` и до облаков за пределами вашей сети код не гарантирует; при обрывах TLS к Weaviate см. раздел [ниже](#weaviate-ssl-connection-reset).

Структура кода согласована с [Guide](https://github.com/SpiritWalker84/Guide) (`docs/conventions/`).

## Стек

Python **3.12**, **weaviate-client** v4, **OpenAI SDK**, **LangChain** (core, openai, text-splitters), **python-telegram-bot**, **httpx**, **BeautifulSoup4**, **lxml**, **python-dotenv**, Docker / Compose. Пакет в **`src/vpg04/`**; установка: `pip install -e .` (см. `pyproject.toml`).

## Структура

| Путь | Назначение |
|------|------------|
| `src/vpg04/` | Конфиг, эмбеддинги, `weaviate_store`, RAG, `url_ingest`, `text_ingest`, `tools`, `telegram_bot` |
| `main.py` | CLI: тест Weaviate, `--ingest-url`, `--ask`, демо `@tool` |
| `docker-compose.yml`, `Dockerfile` | Запуск бота в контейнере |
| `pyproject.toml` | Editable-установка пакета `vpg04`, скрипт `vpg04-telegram` |
| `data/` | Зарезервировано под локальные файлы / volume (`.gitkeep`) |
| `.env.example` | Переменные окружения |

## Запуск

### Docker Compose (основной способ)

```bash
cp .env.example .env
# WEAVIATE_URL, WEAVIATE_API_KEY, TELEGRAM_BOT_TOKEN, OPENAI_API_KEY

docker compose up -d --build
docker compose logs -f bot
```

Контейнер: `python -m vpg04.telegram_bot`.

### Локально

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
```

Бот:

```bash
python -m vpg04.telegram_bot
# или: vpg04-telegram
```

CLI (тест интеграции + демо cat fact):

```bash
python main.py
```

Дополнительно:

```bash
python main.py --skip-integration --ingest-url "https://example.com"
python main.py --skip-integration --ask "Вопрос по содержимому базы"
```

## Команды бота

| Команда | Действие |
|---------|----------|
| `/start`, `/help` | Справка |
| Текст (не команда) | Гибрид: контекст из Weaviate при сильном совпадении, иначе только LLM ([см. ниже](#hybrid-rag-llm)) |
| `/add_text …` | Произвольный текст → чанки → эмбеддинги → Weaviate |
| `/add_url https://…` | Страница → чанки → эмбеддинги → Weaviate |
| `/search запрос` | Сырой топ совпадений из Weaviate |
| `/cat` | Случайный факт о котах (GET catfact.ninja, `@tool`) |

## Конфигурация

См. **`.env.example`**. `EMBEDDING_DIMENSION` должен совпадать с размерностью векторов в классе Weaviate (по умолчанию **1536** для `text-embedding-3-small`).

| Переменная | Обязательность | Описание |
|------------|----------------|----------|
| `OPENAI_API_KEY` | да | Ключ ProxyAPI / совместимого API |
| `OPENAI_API_BASE` | нет | По умолчанию `https://api.proxyapi.ru/openai/v1`; запасной ключ `OPENAI_BASE_URL` |
| `WEAVIATE_URL` | да | REST endpoint кластера |
| `WEAVIATE_API_KEY` | да | API key Weaviate Cloud |
| `TELEGRAM_BOT_TOKEN` | да (для бота) | Токен от [@BotFather](https://t.me/BotFather); для только `main.py` не нужен |
| `WEAVIATE_COLLECTION_NAME` | нет | Имя класса в Weaviate (по умолчанию `RagChunk`) |
| `OPENAI_EMBEDDING_MODEL` / `EMBEDDING_MODEL` | нет | Эмбеддинги |
| `OPENAI_CHAT_MODEL` / `OPENAI_MODEL` | нет | Чат для RAG |
| `EMBEDDING_DIMENSION` | нет | **1536** под `text-embedding-3-small` |
| `LANGCHAIN_TRACING_V2` | нет | `false` — без LangSmith |
| `WEAVIATE_INIT_TIMEOUT` | нет | Секунды на первое подключение (по умолчанию 60) |
| `WEAVIATE_TRUST_ENV` | нет | `true` — учитывать `HTTP_PROXY`/`HTTPS_PROXY` |
| `RAG_MIN_SCORE` | нет | Порог **лучшего** score чанка (0..1): выше — включается режим с контекстом из Weaviate; ниже — ответ **только** от LLM. По умолчанию **0.4**; см. [ниже](#hybrid-rag-llm) |

Секреты в git не коммитить.

<a id="hybrid-rag-llm"></a>
### Гибридный ответ (RAG + LLM)

1. Сначала выполняется поиск в **Weaviate**. Если чанков нет или **score лучшего** чанка **ниже** `RAG_MIN_SCORE` — в ProxyAPI уходит **один** запрос: ответ **только из общих знаний** модели (без шаблонов «в базе нет данных»).

2. Если score **не ниже** порога — в промпт подставляются найденные фрагменты. Они **могут быть не по теме** вопроса (семантика всё же нашла что-то «похожее»). В этом случае промпт **требует** не отвечать отказом «во фрагментах нет информации», а **дополнять ответ общими знаниями**, если контекст вопрос не закрывает.

3. Если модель всё ещё «цепляется» к нерелевантным чанкам, **увеличьте** `RAG_MIN_SCORE` (например **0.5**–**0.6**), чтобы чаще использовать чистый ответ LLM без подмешивания слабых совпадений из базы.

### Weaviate: SSL, connection reset

Ошибки вроде **`SSL: UNEXPECTED_EOF`** / **`Connection reset by peer`** — сетевой доступ к кластеру, не логика бота.

1. Проверьте `WEAVIATE_URL` и ключ в [консоли Weaviate](https://console.weaviate.cloud/).
2. С хоста: `curl -sS -o /dev/null -w "%{http_code}\n" "https://<хост>/v1/.well-known/ready"` — ожидается **200**.
3. Если из Docker не ходит, а с хоста ходит — запустите бота локально или проверьте `curl` внутри контейнера; при фильтрации трафика — VPN.
4. Увеличьте `WEAVIATE_INIT_TIMEOUT`; при прокси — `WEAVIATE_TRUST_ENV=true` и переменные прокси.

## Разработка и тесты

```bash
pip install -e .
python -m compileall -q src/vpg04
python -c "import vpg04; from vpg04.rag_agent import RAGAgent"
```

Автотесты не обязательны для минимального сценария; при добавлении — `pytest`.

## Открытый API в @tool

Инструмент **`fetch_random_cat_fact`**: GET `https://catfact.ninja/fact`, разбор JSON, поле `fact`.
