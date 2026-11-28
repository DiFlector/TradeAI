ARG FREQTRADE_IMAGE=freqtradeorg/freqtrade:stable_freqai
FROM ${FREQTRADE_IMAGE}

USER root
COPY services/shared /opt/tradeai_shared
RUN pip install --no-cache-dir "psycopg[binary]>=3.2,<4.0" /opt/tradeai_shared

COPY services/freqtrade/entrypoint.sh /usr/local/bin/tradeai-freqtrade-entrypoint.sh
RUN chmod +x /usr/local/bin/tradeai-freqtrade-entrypoint.sh

USER ftuser
ENTRYPOINT ["/usr/local/bin/tradeai-freqtrade-entrypoint.sh"]
