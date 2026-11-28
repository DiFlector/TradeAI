FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY services/shared /opt/tradeai_shared
COPY services/ai-worker /app

RUN pip install --no-cache-dir /opt/tradeai_shared .

CMD ["python", "-m", "tradeai_ai_worker.main", "worker"]
