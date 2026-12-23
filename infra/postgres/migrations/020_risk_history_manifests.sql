-- Источники доказательств истории добавляются только администратором;
-- backend и AI-worker получают чтение, но не право подтверждать baseline.
CREATE TABLE IF NOT EXISTS app.risk_history_manifests (
    id TEXT PRIMARY KEY,
    account_scope TEXT NOT NULL CHECK (account_scope = 'freqtrade_dry_run'),
    kind TEXT NOT NULL CHECK (kind IN ('config_lineage', 'fills', 'bid_ticks')),
    source_name TEXT NOT NULL CHECK (length(source_name) > 0),
    coverage_start TIMESTAMPTZ NOT NULL,
    coverage_end TIMESTAMPTZ NOT NULL CHECK (coverage_end >= coverage_start),
    captured_at TIMESTAMPTZ NOT NULL,
    payload JSONB NOT NULL,
    sha256 TEXT NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
REVOKE ALL ON app.risk_history_manifests FROM PUBLIC;
REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON app.risk_history_manifests FROM :"backend_user", :"ai_worker_user";
GRANT SELECT ON app.risk_history_manifests TO :"backend_user", :"ai_worker_user";
