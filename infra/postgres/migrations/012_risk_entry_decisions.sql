-- Only Freqtrade records its actual per-entry checks; backend is read-only.
CREATE TABLE IF NOT EXISTS freqtrade.risk_entry_decisions (
    id BIGSERIAL PRIMARY KEY,
    pair TEXT NOT NULL,
    risk_context_id BIGINT,
    checked_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    allowed BOOLEAN NOT NULL,
    reasons JSONB NOT NULL,
    entry_tag TEXT
);
CREATE INDEX IF NOT EXISTS idx_risk_entry_decisions_checked
    ON freqtrade.risk_entry_decisions (checked_at DESC, id DESC);
GRANT SELECT, INSERT ON freqtrade.risk_entry_decisions TO :"freqtrade_user";
GRANT USAGE, SELECT ON SEQUENCE freqtrade.risk_entry_decisions_id_seq TO :"freqtrade_user";
GRANT SELECT ON freqtrade.risk_entry_decisions TO :"backend_user";
