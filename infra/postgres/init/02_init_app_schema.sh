#!/usr/bin/env bash
set -euo pipefail

psql -v ON_ERROR_STOP=1 \
  --username "$POSTGRES_USER" \
  --dbname "$POSTGRES_DB" \
  -v backend_user="$BACKEND_DB_USER" \
  -v ai_worker_user="$AI_WORKER_DB_USER" <<'EOSQL'
-- Таблица heartbeats микросервисов
CREATE TABLE IF NOT EXISTS app.service_heartbeats (
    service_name TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    version TEXT NOT NULL DEFAULT '0.1.0',
    mode TEXT NOT NULL DEFAULT 'dry_run',
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Отчёты качества OHLCV-данных (Этап 1 ROADMAP)
CREATE TABLE IF NOT EXISTS app.data_quality_reports (
    id BIGSERIAL PRIMARY KEY,
    exchange TEXT NOT NULL DEFAULT 'bybit',
    pair TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    dataset_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    start_ts TIMESTAMPTZ,
    end_ts TIMESTAMPTZ,
    missing_candles INTEGER NOT NULL DEFAULT 0,
    duplicate_candles INTEGER NOT NULL DEFAULT 0,
    invalid_ohlcv_rows INTEGER NOT NULL DEFAULT 0,
    passed BOOLEAN NOT NULL DEFAULT FALSE,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Карточки экспериментов и backtest/walk-forward прогонов (Этапы 2-3 ROADMAP)
CREATE TABLE IF NOT EXISTS app.experiments (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    stage TEXT NOT NULL,
    hypothesis TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    model_name TEXT,
    pair TEXT NOT NULL DEFAULT 'BTC/USDT',
    timeframe TEXT NOT NULL DEFAULT '15m',
    status TEXT NOT NULL DEFAULT 'recorded',
    config_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    limitations TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Журнал риск-событий и статуса Kill Switch (Этап 4 ROADMAP)
CREATE TABLE IF NOT EXISTS app.risk_events (
    id BIGSERIAL PRIMARY KEY,
    event_type TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'info',
    kill_switch_active BOOLEAN NOT NULL DEFAULT FALSE,
    message TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Базовая запись начального состояния риск-контура
INSERT INTO app.risk_events (event_type, severity, kill_switch_active, message, metadata)
VALUES (
    'system_init',
    'info',
    FALSE,
    'Инициализация безопасного контура: dry_run=true, trading_mode=spot, live-ключи отсутствуют.',
    '{"dry_run": true, "trading_mode": "spot", "whitelist": ["BTC/USDT"]}'::jsonb
);

-- Настройки безопасного dry-run контура и UI (только для авторизованного оператора)
CREATE TABLE IF NOT EXISTS app.runtime_settings (
    id SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    kill_switch_active BOOLEAN NOT NULL DEFAULT FALSE,
    dry_run_entries_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    max_open_trades INTEGER NOT NULL DEFAULT 1,
    max_daily_loss_pct DOUBLE PRECISION NOT NULL DEFAULT 3.0,
    max_drawdown_pct DOUBLE PRECISION NOT NULL DEFAULT 10.0,
    auto_refresh_sec INTEGER NOT NULL DEFAULT 15,
    updated_by TEXT NOT NULL DEFAULT 'system',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO app.runtime_settings (id) VALUES (1) ON CONFLICT (id) DO NOTHING;

-- Права на таблицы и последовательности схемы app
SELECT format('GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA app TO %I, %I', :'backend_user', :'ai_worker_user');
\gexec
SELECT format('GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA app TO %I, %I', :'backend_user', :'ai_worker_user');
\gexec
EOSQL

# Применяем дополнительные миграции схемы app (если смонтированы)
if [ -d /migrations ]; then
  for migration in /migrations/*.sql; do
    [ -f "$migration" ] || continue
    psql -v ON_ERROR_STOP=1 -v backend_user="$BACKEND_DB_USER" -v ai_worker_user="$AI_WORKER_DB_USER" -v freqtrade_user="$FREQTRADE_DB_USER" --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" -f "$migration"
  done
fi
