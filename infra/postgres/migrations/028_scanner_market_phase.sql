-- =============================================================================
-- Миграция 028: Расширенные рыночные фазы сканера (market_phase)
-- =============================================================================

ALTER TABLE app.scanner_results
    ADD COLUMN IF NOT EXISTS market_phase TEXT;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'scanner_results_market_phase_check'
    ) THEN
        ALTER TABLE app.scanner_results
            ADD CONSTRAINT scanner_results_market_phase_check
            CHECK (
                market_phase IS NULL OR market_phase IN (
                    'capitulation',
                    'breakdown',
                    'breakout_up',
                    'support_test',
                    'resistance_test',
                    'pullback_in_uptrend',
                    'rebound',
                    'squeeze',
                    'accumulation',
                    'uptrend',
                    'downtrend',
                    'unknown'
                )
            );
    END IF;
END
$$;
