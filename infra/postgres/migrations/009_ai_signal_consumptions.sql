-- Идемпотентность AI-источников: одна попытка виртуального входа на анализ.
-- Запись производится только исполнителем Freqtrade до отправки заявки.
CREATE TABLE IF NOT EXISTS freqtrade.ai_signal_consumptions (
    analysis_id BIGINT PRIMARY KEY CHECK (analysis_id > 0),
    pair TEXT NOT NULL,
    claimed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
GRANT SELECT, INSERT ON freqtrade.ai_signal_consumptions TO :"freqtrade_user";
GRANT SELECT ON freqtrade.ai_signal_consumptions TO :"backend_user";
