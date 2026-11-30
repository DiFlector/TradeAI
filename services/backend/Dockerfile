# syntax=docker/dockerfile:1.7
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Слой 1: внешние зависимости (кэшируется, пока не меняются версии библиотек)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
      "setuptools>=69.0" \
      "fastapi>=0.115,<1.0" \
      "httpx>=0.27,<1.0" \
      "psycopg[binary]>=3.2,<4.0" \
      "pydantic>=2.7,<3.0" \
      "pydantic-settings>=2.3,<3.0" \
      "sqlalchemy>=2.0,<3.0" \
      "uvicorn[standard]>=0.30,<1.0"

# Слой 2: локальные пакеты (пересобирается за ~1с без обращения в сеть)
COPY services/shared /opt/tradeai_shared
COPY services/backend /app

RUN pip install --no-cache-dir --no-deps --no-build-isolation -e /opt/tradeai_shared -e .

EXPOSE 8000
CMD ["uvicorn", "tradeai_backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload", "--reload-dir", "/app/tradeai_backend", "--reload-dir", "/opt/tradeai_shared/tradeai_shared"]
