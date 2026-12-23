-- =============================================================================
-- Миграция 026: Режим confluence для ai_signal_mode и аудит сигналов мульти-рукавов
-- =============================================================================

ALTER TABLE app.runtime_settings
    DROP CONSTRAINT IF EXISTS runtime_settings_ai_signal_mode_check;

ALTER TABLE app.runtime_settings
    ADD CONSTRAINT runtime_settings_ai_signal_mode_check
    CHECK (ai_signal_mode IN ('off', 'veto', 'signal', 'confluence'));

CREATE TABLE IF NOT EXISTS freqtrade.strategy_sleeve_signals (
    id BIGSERIAL PRIMARY KEY,
    sleeve TEXT NOT NULL,
    pair TEXT NOT NULL,
    candle_ts TIMESTAMPTZ NOT NULL,
    taken BOOLEAN NOT NULL DEFAULT FALSE,
    reason TEXT NOT NULL DEFAULT '',
    score INTEGER,
    stake_usdt DOUBLE PRECISION,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_strategy_sleeve_signals_created
    ON freqtrade.strategy_sleeve_signals (created_at DESC, id DESC);

GRANT SELECT, INSERT ON freqtrade.strategy_sleeve_signals TO :"freqtrade_user";
GRANT USAGE, SELECT ON SEQUENCE freqtrade.strategy_sleeve_signals_id_seq TO :"freqtrade_user";
GRANT SELECT ON freqtrade.strategy_sleeve_signals TO :"backend_user";
GRANT SELECT ON freqtrade.strategy_sleeve_signals TO :"ai_worker_user";
