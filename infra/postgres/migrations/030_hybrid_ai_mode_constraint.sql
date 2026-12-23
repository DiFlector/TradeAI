-- =============================================================================
-- Миграция 030: Режим hybrid (Confluence + изолированный AI-рукав s5_ai_direct)
-- =============================================================================

ALTER TABLE app.runtime_settings
    DROP CONSTRAINT IF EXISTS runtime_settings_ai_signal_mode_check;

ALTER TABLE app.runtime_settings
    ADD CONSTRAINT runtime_settings_ai_signal_mode_check
    CHECK (ai_signal_mode IN ('off', 'veto', 'signal', 'confluence', 'hybrid'));
