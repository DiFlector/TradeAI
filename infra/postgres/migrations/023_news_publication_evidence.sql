-- Наблюдение официального времени сохраняется отдельно от первоначальной записи.
CREATE TABLE IF NOT EXISTS app.news_publication_evidence (
  news_id BIGINT NOT NULL REFERENCES app.news_items(id) ON DELETE CASCADE,
  published_at TIMESTAMPTZ NOT NULL,
  provenance TEXT NOT NULL,
  verified_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (news_id, provenance, published_at)
);
CREATE INDEX IF NOT EXISTS idx_news_publication_evidence_latest
  ON app.news_publication_evidence (news_id, verified_at DESC);

-- Старый dateTimestamp Bybit не является временем публикации. Без нового
-- подтверждения не приписываем его новости и не используем в риск-гейте.
CREATE OR REPLACE VIEW app.news_items_effective AS
SELECT n.id, n.dedup_hash, n.source, n.title, n.summary, n.sanitized_text, n.url,
       CASE WHEN n.source='bybit_announcements' THEN p.published_at ELSE n.published_at END AS published_at,
       n.related_symbols, n.sentiment, n.impact, n.reliability, n.recheck_triggered,
       n.metadata, n.created_at,
       CASE WHEN n.source='bybit_announcements'
            THEN p.published_at IS NOT NULL AND p.published_at <= NOW() AND p.verified_at <= NOW()
            ELSE n.publication_time_verified END AS publication_time_verified,
       p.verified_at AS publication_verified_at
FROM app.news_items n
LEFT JOIN LATERAL (
  SELECT e.published_at, e.verified_at
  FROM app.news_publication_evidence e
  WHERE e.news_id=n.id AND e.provenance='bybit.publishTime' AND e.verified_at <= NOW()
  ORDER BY e.verified_at DESC LIMIT 1
) p ON n.source='bybit_announcements';

GRANT SELECT ON app.news_publication_evidence, app.news_items_effective TO :"backend_user";
GRANT SELECT, INSERT ON app.news_publication_evidence TO :"ai_worker_user";
GRANT SELECT ON app.news_items_effective TO :"ai_worker_user";
