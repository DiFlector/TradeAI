-- Изолированная таблица для point-in-time фиксации решений с новостями в исследовании micro-spot (v2).
-- Не изменяет действующие таблицы Freqtrade и AI-контура.
CREATE TABLE IF NOT EXISTS app.micro_spot_news_decisions (
  id BIGSERIAL PRIMARY KEY,
  run_id TEXT NOT NULL,
  pair TEXT NOT NULL,
  timeframe TEXT NOT NULL,
  decision_bar_utc TIMESTAMPTZ NOT NULL,
  variant TEXT NOT NULL CHECK (variant IN ('no_news', 'news_risk_filter', 'news_positive_entry')),
  news_coverage_status TEXT NOT NULL CHECK (news_coverage_status IN ('covered', 'missing_archive', 'stale_sources')),
  news_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
  news_snapshot JSONB NOT NULL DEFAULT '[]'::jsonb,
  decision TEXT NOT NULL CHECK (
    decision IN ('enter', 'skip_risk_filter', 'skip_no_positive_event', 'skip_no_ta_signal', 'skip_missing_coverage')
  ),
  decision_reason TEXT NOT NULL,
  entry_price DOUBLE PRECISION,
  outcome_1h_pct DOUBLE PRECISION,
  outcome_4h_pct DOUBLE PRECISION,
  outcome_12h_pct DOUBLE PRECISION,
  trade_net_return_pct DOUBLE PRECISION,
  outcome_observed_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  UNIQUE (run_id, pair, timeframe, decision_bar_utc, variant)
);

CREATE INDEX IF NOT EXISTS idx_micro_spot_news_decisions_bar
  ON app.micro_spot_news_decisions (pair, timeframe, decision_bar_utc DESC);

GRANT SELECT ON app.micro_spot_news_decisions TO :"backend_user";
GRANT SELECT, INSERT, UPDATE ON app.micro_spot_news_decisions TO :"ai_worker_user";
GRANT USAGE, SELECT ON SEQUENCE app.micro_spot_news_decisions_id_seq TO :"ai_worker_user";
