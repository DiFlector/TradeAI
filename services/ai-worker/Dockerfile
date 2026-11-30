# syntax=docker/dockerfile:1.7
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Слой 1: внешние зависимости (кэшируется, пока не меняются версии библиотек)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
      "setuptools>=69.0" \
      "numpy>=2.0,<3.0" \
      "pandas>=2.2,<3.0" \
      "pyarrow>=17.0,<24.0" \
      "psycopg[binary]>=3.2,<4.0" \
      "pydantic>=2.7,<3.0" \
      "pydantic-settings>=2.3,<3.0" \
      "sqlalchemy>=2.0,<3.0"

# Слой 2: локальные пакеты (пересобирается за ~1с без обращения в сеть)
COPY services/shared /opt/tradeai_shared
COPY services/ai-worker /app

RUN pip install --no-cache-dir --no-deps --no-build-isolation -e /opt/tradeai_shared -e .

CMD ["python", "-m", "tradeai_ai_worker.main", "worker"]
