-- Отдельная версионированная классификация факта события. Старые оценки не переписываются.
CREATE TABLE IF NOT EXISTS app.news_event_assessments (
  id BIGSERIAL PRIMARY KEY,
  news_id BIGINT NOT NULL REFERENCES app.news_items(id) ON DELETE CASCADE,
  analysis_version TEXT NOT NULL,
  model TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'ready', 'error')),
  payload JSONB,
  attempts INTEGER NOT NULL DEFAULT 0,
  lease_token TEXT,
  lease_until TIMESTAMPTZ,
  next_retry_at TIMESTAMPTZ,
  assessed_at TIMESTAMPTZ,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  UNIQUE (news_id, analysis_version)
);
CREATE INDEX IF NOT EXISTS idx_news_event_status ON app.news_event_assessments(status, updated_at);

CREATE TABLE IF NOT EXISTS app.news_event_history (
  assessment_id BIGINT NOT NULL REFERENCES app.news_event_assessments(id) ON DELETE CASCADE,
  assessed_at TIMESTAMPTZ NOT NULL,
  model TEXT NOT NULL,
  payload JSONB,
  archived_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (assessment_id, assessed_at)
);

CREATE TABLE IF NOT EXISTS app.news_event_model_health (
  model TEXT PRIMARY KEY,
  reachable BOOLEAN NOT NULL DEFAULT FALSE,
  checked_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  last_success_at TIMESTAMPTZ,
  consecutive_errors INTEGER NOT NULL DEFAULT 0 CHECK (consecutive_errors >= 0)
);

CREATE TABLE IF NOT EXISTS app.news_event_recheck_links (
  assessment_id BIGINT NOT NULL REFERENCES app.news_event_assessments(id) ON DELETE CASCADE,
  symbol TEXT NOT NULL,
  recheck_event_id BIGINT NOT NULL REFERENCES app.ai_recheck_events(id),
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (assessment_id, symbol)
);

GRANT SELECT ON app.news_event_assessments, app.news_event_history, app.news_event_model_health, app.news_event_recheck_links TO :"backend_user";
GRANT SELECT, INSERT, UPDATE ON app.news_event_assessments, app.news_event_history, app.news_event_model_health, app.news_event_recheck_links TO :"ai_worker_user";
GRANT USAGE, SELECT ON SEQUENCE app.news_event_assessments_id_seq TO :"ai_worker_user";
