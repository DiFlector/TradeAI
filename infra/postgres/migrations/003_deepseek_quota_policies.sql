-- =============================================================================
-- Миграция 003: Политики квот DeepSeek API (Этап A8)
-- =============================================================================

INSERT INTO app.llm_quota_policies (
    provider, model, enabled, chat_only,
    rpm_limit, tpm_limit, rpd_limit,
    reserved_for_auto_rpd, reserved_for_auto_rpm,
    reset_timezone, updated_by
)
VALUES
    ('deepseek', 'deepseek-chat', TRUE, FALSE, 30, 500000, 1000, 50, 2, 'Europe/Moscow', 'system'),
    ('deepseek', 'deepseek-reasoner', TRUE, FALSE, 15, 250000, 300, 30, 2, 'Europe/Moscow', 'system')
ON CONFLICT (provider, model) DO NOTHING;
