-- =============================================================================
-- Миграция 021: Политика квот для Gemini 4 Hydrogen (только ежедневный автоанализ)
-- Лимиты Free Tier: 5 RPM, 250 000 TPM, 20 RPD (100% резерв под auto, 0 для чата)
-- =============================================================================

INSERT INTO app.llm_quota_policies (
    provider, model, enabled, chat_only,
    rpm_limit, tpm_limit, rpd_limit,
    reserved_for_auto_rpd, reserved_for_auto_rpm,
    reset_timezone, updated_by
)
VALUES
    ('gemini', 'gemini-4-hydrogen', TRUE, FALSE, 5, 250000, 20, 20, 5, 'America/Los_Angeles', 'system')
ON CONFLICT (provider, model) DO NOTHING;
