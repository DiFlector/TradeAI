-- =============================================================================
-- Миграция 029: Стадии пост-обвальной динамики сканера (post_drop_stage)
-- =============================================================================

ALTER TABLE app.scanner_results
    ADD COLUMN IF NOT EXISTS post_drop_stage TEXT;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'scanner_results_post_drop_stage_check'
    ) THEN
        ALTER TABLE app.scanner_results
            ADD CONSTRAINT scanner_results_post_drop_stage_check
            CHECK (
                post_drop_stage IS NULL OR post_drop_stage IN (
                    'normal',
                    'crash_selloff',
                    'drop_resistance',
                    'weak_relief_bounce',
                    'failed_bounce_risk',
                    'base_higher_low',
                    'confirmed_recovery',
                    'unknown'
                )
            );
    END IF;
END
$$;
