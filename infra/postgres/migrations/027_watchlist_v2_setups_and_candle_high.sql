-- =============================================================================
-- Миграция 027: Watchlist v2 (откат/пробой, касание зоны, верхняя отмена, candle_high)
-- =============================================================================

ALTER TABLE app.scanner_results
    ADD COLUMN IF NOT EXISTS candle_high_price DOUBLE PRECISION;

ALTER TABLE app.ai_analyses
    ADD COLUMN IF NOT EXISTS watch_setup_type TEXT;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'ai_analyses_watch_setup_type_check'
    ) THEN
        ALTER TABLE app.ai_analyses
            ADD CONSTRAINT ai_analyses_watch_setup_type_check
            CHECK (watch_setup_type IS NULL OR watch_setup_type IN ('pullback', 'breakout'));
    END IF;
END
$$;

ALTER TABLE app.ai_watchlist
    ADD COLUMN IF NOT EXISTS setup_type TEXT NOT NULL DEFAULT 'pullback',
    ADD COLUMN IF NOT EXISTS reference_price DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS upper_invalidation_price DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS zone_touched_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS zone_touched_price DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS resolution_note TEXT NOT NULL DEFAULT '';

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'ai_watchlist_setup_type_check'
    ) THEN
        ALTER TABLE app.ai_watchlist
            ADD CONSTRAINT ai_watchlist_setup_type_check
            CHECK (setup_type IN ('pullback', 'breakout'));
    END IF;
END
$$;

CREATE INDEX IF NOT EXISTS idx_ai_watchlist_resolved_created
    ON app.ai_watchlist (resolved_at DESC NULLS LAST, created_at DESC);
