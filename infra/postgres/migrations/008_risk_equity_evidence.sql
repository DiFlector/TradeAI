-- Отдельная история виртуального портфеля; записи не инициализируют базу риска.
CREATE TABLE IF NOT EXISTS app.dry_run_equity_samples (
    id BIGSERIAL PRIMARY KEY,
    account_scope TEXT NOT NULL CHECK (account_scope = 'freqtrade_dry_run'),
    observed_at TIMESTAMPTZ NOT NULL,
    equity_quote NUMERIC NOT NULL CHECK (equity_quote > 0),
    exposure_quote NUMERIC NOT NULL CHECK (exposure_quote >= 0),
    source_details JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (account_scope, observed_at)
);

-- Только независимое подтверждение происхождения и непрерывности всей истории
-- может сделать запись пригодной для оценки: текущее equity не задаёт peak.
CREATE TABLE IF NOT EXISTS app.dry_run_equity_baselines (
    id BIGSERIAL PRIMARY KEY,
    account_scope TEXT NOT NULL CHECK (account_scope = 'freqtrade_dry_run'),
    daily_boundary_utc TIMESTAMPTZ NOT NULL,
    daily_equity NUMERIC NOT NULL CHECK (daily_equity > 0),
    peak_equity NUMERIC NOT NULL CHECK (peak_equity > 0),
    account_start TIMESTAMPTZ NOT NULL,
    coverage_start TIMESTAMPTZ NOT NULL,
    coverage_end TIMESTAMPTZ NOT NULL,
    daily_baseline_verified BOOLEAN NOT NULL DEFAULT FALSE,
    continuous_history_verified BOOLEAN NOT NULL DEFAULT FALSE,
    evidence JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (coverage_start <= account_start),
    CHECK (account_start <= coverage_end)
);
CREATE INDEX IF NOT EXISTS idx_dry_run_equity_samples_time
    ON app.dry_run_equity_samples (account_scope, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_dry_run_equity_baselines_time
    ON app.dry_run_equity_baselines (account_scope, daily_boundary_utc DESC, created_at DESC);

GRANT SELECT, INSERT ON app.dry_run_equity_samples TO :"backend_user";
GRANT USAGE, SELECT ON SEQUENCE app.dry_run_equity_samples_id_seq TO :"backend_user";
GRANT SELECT ON app.dry_run_equity_baselines TO :"backend_user", :"ai_worker_user";
