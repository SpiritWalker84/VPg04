# RAG + Telegram-бот (Python 3.12) — см. Guide: docker-and-compose.md
# Структура как в VPg02: исходники в src/, PYTHONPATH указывает на каталог с пакетами.
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY main.py ./

# По умолчанию — интерфейс чата в Telegram; CLI: переопределите CMD на python main.py
CMD ["python", "-m", "vpg04.telegram_bot"]
