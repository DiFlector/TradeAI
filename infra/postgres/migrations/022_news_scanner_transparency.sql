-- Отдельные оценки не переписывают первоначальные новости и сохраняют время оценки.
ALTER TABLE app.scanner_results
  ADD COLUMN IF NOT EXISTS score_breakdown JSONB,
  ADD COLUMN IF NOT EXISTS trend_regime TEXT,
  ADD COLUMN IF NOT EXISTS is_high_volatility BOOLEAN,
  ADD COLUMN IF NOT EXISTS score_version TEXT NOT NULL DEFAULT 'legacy';

CREATE TABLE IF NOT EXISTS app.news_rule_assessments (
  news_id BIGINT NOT NULL REFERENCES app.news_items(id) ON DELETE CASCADE,
  rule_version TEXT NOT NULL,
  related_symbols JSONB NOT NULL,
  sentiment TEXT NOT NULL CHECK (sentiment IN ('positive', 'neutral', 'negative')),
  impact TEXT NOT NULL CHECK (impact IN ('low', 'medium', 'high')),
  sentiment_evidence BOOLEAN NOT NULL,
  impact_evidence BOOLEAN NOT NULL,
  evidence JSONB NOT NULL DEFAULT '{}'::jsonb,
  assessed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (news_id, rule_version)
);

-- Только справочная оценка. Торговый гейт и app.ai_analyses эту таблицу не читают.
CREATE TABLE IF NOT EXISTS app.news_advisory (
  news_id BIGINT PRIMARY KEY REFERENCES app.news_items(id) ON DELETE CASCADE,
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'ready', 'error')),
  model TEXT NOT NULL DEFAULT '',
  sentiment TEXT CHECK (sentiment IN ('positive', 'neutral', 'negative', 'uncertain')),
  impact TEXT CHECK (impact IN ('low', 'medium', 'high', 'uncertain')),
  explanation TEXT NOT NULL DEFAULT '',
  payload JSONB,
  attempts INTEGER NOT NULL DEFAULT 0,
  lease_token TEXT,
  lease_until TIMESTAMPTZ,
  next_retry_at TIMESTAMPTZ,
  assessed_at TIMESTAMPTZ,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER TABLE app.news_advisory ADD COLUMN IF NOT EXISTS analysis_version TEXT NOT NULL DEFAULT 'legacy';

CREATE TABLE IF NOT EXISTS app.news_advisory_history (
  news_id BIGINT NOT NULL REFERENCES app.news_items(id) ON DELETE CASCADE,
  analysis_version TEXT NOT NULL,
  model TEXT NOT NULL,
  sentiment TEXT,
  impact TEXT,
  explanation TEXT NOT NULL DEFAULT '',
  payload JSONB,
  assessed_at TIMESTAMPTZ NOT NULL,
  archived_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (news_id, analysis_version, assessed_at)
);

-- Время оценки, базовая свеча и будущая свеча хранятся отдельно от новости.
CREATE TABLE IF NOT EXISTS app.news_price_observations (
  news_id BIGINT NOT NULL REFERENCES app.news_items(id) ON DELETE CASCADE,
  symbol TEXT NOT NULL,
  horizon_minutes INTEGER NOT NULL CHECK (horizon_minutes IN (15, 60, 240, 1440)),
  predicted_direction TEXT NOT NULL CHECK (predicted_direction IN ('positive', 'negative', 'neutral', 'uncertain')),
  predicted_strength INTEGER CHECK (predicted_strength BETWEEN -10 AND 10),
  relation TEXT NOT NULL CHECK (relation IN ('direct', 'indirect', 'uncertain')),
  analysis_at TIMESTAMPTZ NOT NULL,
  anchor_close_at TIMESTAMPTZ NOT NULL,
  target_close_at TIMESTAMPTZ NOT NULL,
  anchor_price DOUBLE PRECISION,
  target_price DOUBLE PRECISION,
  change_pct DOUBLE PRECISION,
  observed_at TIMESTAMPTZ,
  last_attempt_at TIMESTAMPTZ,
  error_kind TEXT NOT NULL DEFAULT '',
  PRIMARY KEY (news_id, symbol, horizon_minutes, analysis_at)
);
CREATE INDEX IF NOT EXISTS idx_news_price_observations_due
  ON app.news_price_observations(target_close_at) WHERE observed_at IS NULL;
ALTER TABLE app.news_price_observations ADD COLUMN IF NOT EXISTS evidence_verified BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE app.news_price_observations DROP CONSTRAINT IF EXISTS news_price_observations_pkey;
ALTER TABLE app.news_price_observations ADD PRIMARY KEY (news_id, symbol, horizon_minutes, analysis_at);

CREATE TABLE IF NOT EXISTS app.news_source_health (
  source TEXT PRIMARY KEY,
  status TEXT NOT NULL CHECK (status IN ('ok', 'error')),
  last_attempt_at TIMESTAMPTZ NOT NULL,
  last_success_at TIMESTAMPTZ,
  item_count INTEGER NOT NULL DEFAULT 0,
  error_kind TEXT NOT NULL DEFAULT ''
);
ALTER TABLE app.news_source_health DROP CONSTRAINT IF EXISTS news_source_health_status_check;
ALTER TABLE app.news_source_health ADD CONSTRAINT news_source_health_status_check CHECK (status IN ('ok', 'partial', 'error'));

GRANT SELECT ON app.news_rule_assessments, app.news_advisory, app.news_advisory_history, app.news_source_health, app.news_price_observations TO :"backend_user";
GRANT SELECT, INSERT, UPDATE ON app.news_rule_assessments, app.news_advisory, app.news_advisory_history, app.news_source_health, app.news_price_observations TO :"ai_worker_user";
