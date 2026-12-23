-- Старые AI-разборы без provenance нельзя использовать для автоматических
-- решений; история остаётся в БД, активные сценарии завершаются как expired.
UPDATE app.ai_watchlist w
SET status = 'expired', resolved_at = NOW()
WHERE (w.status = 'watching' OR (w.status = 'triggered' AND EXISTS (
           SELECT 1 FROM app.ai_recheck_events e
           WHERE e.event_type = 'watchlist' AND e.source_id = w.id AND e.status IN ('pending', 'running')
      )))
  AND NOT EXISTS (
      SELECT 1 FROM app.ai_analyses a
      JOIN app.scanner_results s ON s.id = a.source_snapshot_id
      WHERE a.id = w.analysis_id AND s.data_quality_valid IS TRUE
        AND s.candle_close_at IS NOT NULL AND s.ticker_at IS NOT NULL
        AND s.ticker_received_at IS NOT NULL AND s.price_source = 'bybit_ticker'
  );

UPDATE app.ai_recheck_events e
SET status = 'expired', updated_at = NOW()
WHERE e.event_type = 'watchlist' AND e.status IN ('pending', 'running')
  AND EXISTS (SELECT 1 FROM app.ai_watchlist w WHERE w.id = e.source_id AND w.status = 'expired');
