-- Исторические записи намеренно остаются неподтверждёнными.
ALTER TABLE app.scanner_results
  ADD COLUMN IF NOT EXISTS candle_close_at TIMESTAMPTZ,
  ADD COLUMN IF NOT EXISTS ticker_at TIMESTAMPTZ,
  ADD COLUMN IF NOT EXISTS ticker_received_at TIMESTAMPTZ,
  ADD COLUMN IF NOT EXISTS price_source TEXT,
  ADD COLUMN IF NOT EXISTS candle_open_price DOUBLE PRECISION,
  ADD COLUMN IF NOT EXISTS candle_low_price DOUBLE PRECISION,
  ADD COLUMN IF NOT EXISTS candle_close_price DOUBLE PRECISION,
  ADD COLUMN IF NOT EXISTS candle_previous_close_price DOUBLE PRECISION,
  ADD COLUMN IF NOT EXISTS data_quality_valid BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE app.ai_analyses
  ADD COLUMN IF NOT EXISTS source_snapshot_id BIGINT REFERENCES app.scanner_results(id);

ALTER TABLE app.news_items ALTER COLUMN published_at DROP NOT NULL;
ALTER TABLE app.news_items
  ADD COLUMN IF NOT EXISTS publication_time_verified BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE app.llm_usage_logs DROP CONSTRAINT IF EXISTS llm_usage_logs_status_check;
ALTER TABLE app.llm_usage_logs ADD CONSTRAINT llm_usage_logs_status_check
  CHECK (status IN ('reserved', 'ok', 'rate_limited', 'error', 'blocked_by_reserve'));

CREATE TABLE IF NOT EXISTS app.ai_recheck_events (
  id BIGSERIAL PRIMARY KEY,
  event_type TEXT NOT NULL CHECK (event_type IN ('watchlist','news_high')),
  source_id BIGINT NOT NULL,
  symbol TEXT NOT NULL,
  timeframe TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','running','completed','expired')),
  expires_at TIMESTAMPTZ NOT NULL,
  lease_token TEXT,
  lease_until TIMESTAMPTZ,
  attempts INTEGER NOT NULL DEFAULT 0,
  result_analysis_id BIGINT REFERENCES app.ai_analyses(id),
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  UNIQUE (event_type, source_id, symbol, timeframe)
);
ALTER TABLE app.ai_analyses ADD COLUMN IF NOT EXISTS recheck_event_id BIGINT REFERENCES app.ai_recheck_events(id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_ai_analyses_recheck_event ON app.ai_analyses(recheck_event_id) WHERE recheck_event_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_ai_recheck_pending ON app.ai_recheck_events(status, expires_at, created_at);
GRANT SELECT, INSERT, UPDATE ON app.ai_recheck_events TO :"backend_user", :"ai_worker_user";
GRANT USAGE, SELECT ON SEQUENCE app.ai_recheck_events_id_seq TO :"backend_user", :"ai_worker_user";
