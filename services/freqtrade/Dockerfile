# syntax=docker/dockerfile:1.7
ARG FREQTRADE_IMAGE=freqtradeorg/freqtrade:stable_freqai
FROM ${FREQTRADE_IMAGE}

USER root

# Слой 1: внешние зависимости (кэшируется намертво)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install "setuptools>=69.0" "psycopg[binary]>=3.2,<4.0"

# Слой 2: локальный tradeai_shared (пересобирается за ~1с без сети)
COPY services/shared /opt/tradeai_shared
RUN pip install --no-cache-dir --no-deps --no-build-isolation /opt/tradeai_shared

COPY services/freqtrade/entrypoint.sh /usr/local/bin/tradeai-freqtrade-entrypoint.sh
RUN chmod +x /usr/local/bin/tradeai-freqtrade-entrypoint.sh

USER ftuser
ENTRYPOINT ["/usr/local/bin/tradeai-freqtrade-entrypoint.sh"]
