-- =============================================================================
-- Миграция 014: Расширенный предварительно собранный снимок риск-контекста
-- Хранит отпечатки виртуального состояния/конфига Freqtrade, оценку портфеля,
-- происхождение каждого значения, актуальные правила пар Bybit Spot и спреды.
-- =============================================================================

CREATE TABLE IF NOT EXISTS app.dry_run_risk_contexts (
    id BIGSERIAL PRIMARY KEY,
    account_scope TEXT NOT NULL CHECK (account_scope = 'freqtrade_dry_run'),
    environment TEXT NOT NULL CHECK (environment = 'dry_run'),
    observed_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL CHECK (expires_at > observed_at),
    state_fingerprint TEXT NOT NULL CHECK (length(state_fingerprint) = 64),
    config_fingerprint TEXT NOT NULL CHECK (length(config_fingerprint) = 64),
    data_ready BOOLEAN NOT NULL DEFAULT FALSE,
    equity_quote NUMERIC,
    exposure_quote NUMERIC,
    daily_loss_pct NUMERIC,
    drawdown_pct NUMERIC,
    daily_equity NUMERIC,
    peak_equity NUMERIC,
    daily_baseline_verified BOOLEAN NOT NULL DEFAULT FALSE,
    continuous_history_verified BOOLEAN NOT NULL DEFAULT FALSE,
    reasons JSONB NOT NULL DEFAULT '[]'::jsonb,
    provenance JSONB NOT NULL DEFAULT '{}'::jsonb,
    instruments JSONB NOT NULL DEFAULT '{}'::jsonb,
    spreads JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_dry_run_risk_contexts_observed
    ON app.dry_run_risk_contexts (account_scope, observed_at DESC, id DESC);

GRANT SELECT, INSERT ON app.dry_run_risk_contexts TO :"backend_user";
GRANT USAGE, SELECT ON SEQUENCE app.dry_run_risk_contexts_id_seq TO :"backend_user";
GRANT SELECT ON app.dry_run_risk_contexts TO :"ai_worker_user";
