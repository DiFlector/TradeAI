-- =============================================================================
-- Миграция 001: Схема БД для AI Analytics & Intelligence Layer (Этап A0)
-- Все временные метки хранятся в UTC (TIMESTAMPTZ); вывод в UI/Telegram — в МСК.
-- Идемпотентная миграция: безопасна при повторном применении.
-- =============================================================================

-- 1. Прогоны Market Scanner (текущие 20 пар Bybit Spot)
CREATE TABLE IF NOT EXISTS app.scanner_runs (
    id BIGSERIAL PRIMARY KEY,
    exchange TEXT NOT NULL DEFAULT 'bybit',
    timeframe TEXT NOT NULL DEFAULT '4h',
    pairs_scanned INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'completed',
    error_message TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app.scanner_results (
    id BIGSERIAL PRIMARY KEY,
    run_id BIGINT NOT NULL REFERENCES app.scanner_runs(id) ON DELETE CASCADE,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL DEFAULT '4h',
    price DOUBLE PRECISION NOT NULL,
    change_24h_pct DOUBLE PRECISION,
    volume_24h_usdt DOUBLE PRECISION,
    spread_pct DOUBLE PRECISION,
    score DOUBLE PRECISION NOT NULL CHECK (score >= 0 AND score <= 100),
    market_regime TEXT NOT NULL DEFAULT 'sideways',
    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    reasons JSONB NOT NULL DEFAULT '[]'::jsonb,
    indicators JSONB NOT NULL DEFAULT '{}'::jsonb,
    levels JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_scanner_results_symbol_created
    ON app.scanner_results (symbol, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_scanner_results_run_score
    ON app.scanner_results (run_id, score DESC);

-- 2. Новости и сентимент (с дедупликацией и флагом высоковлиятельных событий)
CREATE TABLE IF NOT EXISTS app.news_items (
    id BIGSERIAL PRIMARY KEY,
    dedup_hash TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    sanitized_text TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    published_at TIMESTAMPTZ NOT NULL,
    related_symbols JSONB NOT NULL DEFAULT '[]'::jsonb,
    sentiment TEXT NOT NULL DEFAULT 'neutral'
        CHECK (sentiment IN ('positive', 'neutral', 'negative')),
    impact TEXT NOT NULL DEFAULT 'low'
        CHECK (impact IN ('low', 'medium', 'high')),
    reliability DOUBLE PRECISION NOT NULL DEFAULT 0.7,
    recheck_triggered BOOLEAN NOT NULL DEFAULT FALSE,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_news_items_published
    ON app.news_items (published_at DESC);
CREATE INDEX IF NOT EXISTS idx_news_items_impact_published
    ON app.news_items (impact, published_at DESC);

-- 3. Структурированные AI-разборы и приоритетный Watchlist
CREATE TABLE IF NOT EXISTS app.ai_analyses (
    id BIGSERIAL PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL DEFAULT '4h',
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    trigger_source TEXT NOT NULL DEFAULT 'manual'
        CHECK (trigger_source IN ('auto', 'manual', 'watchlist', 'news_high')),
    action TEXT NOT NULL CHECK (action IN ('BUY', 'SELL', 'HOLD')),
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0
        CHECK (confidence >= 0.0 AND confidence <= 1.0),
    market_regime TEXT NOT NULL DEFAULT 'unknown',
    entry_price DOUBLE PRECISION,
    watch_entry_min DOUBLE PRECISION,
    watch_entry_max DOUBLE PRECISION,
    take_profit DOUBLE PRECISION,
    stop_loss DOUBLE PRECISION,
    invalidation_price DOUBLE PRECISION,
    time_horizon TEXT NOT NULL DEFAULT '',
    risk_reward_ratio DOUBLE PRECISION,
    reasoning TEXT NOT NULL DEFAULT '',
    bullish_factors JSONB NOT NULL DEFAULT '[]'::jsonb,
    bearish_factors JSONB NOT NULL DEFAULT '[]'::jsonb,
    invalidation_conditions JSONB NOT NULL DEFAULT '[]'::jsonb,
    risk_check_passed BOOLEAN NOT NULL DEFAULT FALSE,
    risk_check_notes JSONB NOT NULL DEFAULT '[]'::jsonb,
    used_web_search BOOLEAN NOT NULL DEFAULT FALSE,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_analyses_symbol_created
    ON app.ai_analyses (symbol, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ai_analyses_expires
    ON app.ai_analyses (expires_at DESC);

CREATE TABLE IF NOT EXISTS app.ai_watchlist (
    id BIGSERIAL PRIMARY KEY,
    symbol TEXT NOT NULL,
    analysis_id BIGINT REFERENCES app.ai_analyses(id) ON DELETE SET NULL,
    status TEXT NOT NULL DEFAULT 'watching'
        CHECK (status IN ('watching', 'triggered', 'invalidated', 'expired')),
    target_entry_min DOUBLE PRECISION,
    target_entry_max DOUBLE PRECISION,
    invalidation_price DOUBLE PRECISION,
    reason TEXT NOT NULL DEFAULT '',
    expires_at TIMESTAMPTZ NOT NULL,
    last_checked_at TIMESTAMPTZ,
    resolved_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_watchlist_status_symbol
    ON app.ai_watchlist (status, symbol);

-- 4. Чат с ИИ-аналитиком (сессии и сообщения)
CREATE TABLE IF NOT EXISTS app.ai_chat_sessions (
    id BIGSERIAL PRIMARY KEY,
    title TEXT NOT NULL DEFAULT 'Новый диалог',
    provider TEXT NOT NULL DEFAULT 'gemini',
    model TEXT NOT NULL DEFAULT 'gemini-2.5-flash',
    created_by TEXT NOT NULL DEFAULT 'operator',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app.ai_chat_messages (
    id BIGSERIAL PRIMARY KEY,
    session_id BIGINT NOT NULL REFERENCES app.ai_chat_sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    command TEXT,
    provider TEXT,
    model TEXT,
    content TEXT NOT NULL,
    used_web_search BOOLEAN NOT NULL DEFAULT FALSE,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    context_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_chat_messages_session_created
    ON app.ai_chat_messages (session_id, created_at ASC);

-- 5. Политики квот и учёт расхода LLM (резерв под автоанализ отдельно от чата)
CREATE TABLE IF NOT EXISTS app.llm_quota_policies (
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    chat_only BOOLEAN NOT NULL DEFAULT FALSE,
    rpm_limit INTEGER NOT NULL DEFAULT 10 CHECK (rpm_limit > 0),
    tpm_limit INTEGER NOT NULL DEFAULT 250000 CHECK (tpm_limit > 0),
    rpd_limit INTEGER NOT NULL DEFAULT 250 CHECK (rpd_limit > 0),
    reserved_for_auto_rpd INTEGER NOT NULL DEFAULT 40 CHECK (reserved_for_auto_rpd >= 0),
    reserved_for_auto_rpm INTEGER NOT NULL DEFAULT 2 CHECK (reserved_for_auto_rpm >= 0),
    reset_timezone TEXT NOT NULL DEFAULT 'America/Los_Angeles',
    cooldown_until TIMESTAMPTZ,
    updated_by TEXT NOT NULL DEFAULT 'system',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (provider, model),
    CHECK (reserved_for_auto_rpd <= rpd_limit),
    CHECK (reserved_for_auto_rpm <= rpm_limit)
);

INSERT INTO app.llm_quota_policies (
    provider, model, enabled, chat_only,
    rpm_limit, tpm_limit, rpd_limit,
    reserved_for_auto_rpd, reserved_for_auto_rpm,
    reset_timezone, updated_by
)
VALUES
    ('gemini', 'gemini-3.8-flash', TRUE, FALSE, 10, 250000, 250, 40, 2, 'America/Los_Angeles', 'system'),
    ('gemini', 'gemini-3.5-flash-lite', TRUE, FALSE, 15, 250000, 1000, 60, 2, 'America/Los_Angeles', 'system'),
    ('ollama', 'qwen2.5:3b', TRUE, TRUE, 60, 1000000, 100000, 0, 0, 'Europe/Moscow', 'system')
ON CONFLICT (provider, model) DO NOTHING;

CREATE TABLE IF NOT EXISTS app.llm_usage_logs (
    id BIGSERIAL PRIMARY KEY,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('auto', 'chat', 'manual')),
    symbol TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    used_web_search BOOLEAN NOT NULL DEFAULT FALSE,
    status TEXT NOT NULL DEFAULT 'ok'
        CHECK (status IN ('ok', 'rate_limited', 'error', 'blocked_by_reserve')),
    error_message TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_llm_usage_logs_model_created
    ON app.llm_usage_logs (provider, model, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_llm_usage_logs_category_created
    ON app.llm_usage_logs (category, created_at DESC);

-- 6. Журнал и дедупликация единого Telegram-уведомителя
CREATE TABLE IF NOT EXISTS app.notification_logs (
    id BIGSERIAL PRIMARY KEY,
    channel TEXT NOT NULL DEFAULT 'telegram',
    category TEXT NOT NULL
        CHECK (category IN ('critical', 'trade', 'news', 'ai', 'risk', 'digest')),
    dedup_key TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    message_preview TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'sent'
        CHECK (status IN ('sent', 'suppressed_cooldown', 'suppressed_quiet', 'failed')),
    error_message TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_notification_logs_dedup_created
    ON app.notification_logs (dedup_key, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_notification_logs_category_created
    ON app.notification_logs (category, created_at DESC);

-- 7. Выдача прав ролям backend_user и ai_worker_user (при наличии ролей)
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'backend_user') THEN
        GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA app TO backend_user;
        GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA app TO backend_user;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ai_worker_user') THEN
        GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA app TO ai_worker_user;
        GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA app TO ai_worker_user;
    END IF;
END
$$;
