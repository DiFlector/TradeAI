-- =============================================================================
-- Миграция 002: Режим интеграции AI-сигналов в dry-run стратегию (Этап A7)
-- Значения: 'off' (выкл), 'veto' (Режим 2А), 'signal' (Режим 2Б).
-- =============================================================================

ALTER TABLE app.runtime_settings
    ADD COLUMN IF NOT EXISTS ai_signal_mode TEXT NOT NULL DEFAULT 'off';

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'runtime_settings_ai_signal_mode_check'
    ) THEN
        ALTER TABLE app.runtime_settings
            ADD CONSTRAINT runtime_settings_ai_signal_mode_check
            CHECK (ai_signal_mode IN ('off', 'veto', 'signal'));
    END IF;
END
$$;
