#!/usr/bin/env bash
set -euo pipefail

psql -v ON_ERROR_STOP=1 \
  --username "$POSTGRES_USER" \
  --dbname "$POSTGRES_DB" \
  -v freqtrade_user="$FREQTRADE_DB_USER" \
  -v freqtrade_pass="$FREQTRADE_DB_PASSWORD" \
  -v backend_user="$BACKEND_DB_USER" \
  -v backend_pass="$BACKEND_DB_PASSWORD" \
  -v ai_worker_user="$AI_WORKER_DB_USER" \
  -v ai_worker_pass="$AI_WORKER_DB_PASSWORD" <<'EOSQL'
-- Схемы
CREATE SCHEMA IF NOT EXISTS freqtrade;
CREATE SCHEMA IF NOT EXISTS app;

-- Отключаем публичный доступ к схемам
REVOKE ALL ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON SCHEMA freqtrade FROM PUBLIC;
REVOKE ALL ON SCHEMA app FROM PUBLIC;

-- Создание ролей через \gexec (корректная подстановка переменных psql)
SELECT format('CREATE ROLE %I LOGIN PASSWORD %L', :'freqtrade_user', :'freqtrade_pass')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'freqtrade_user');
\gexec

SELECT format('CREATE ROLE %I LOGIN PASSWORD %L', :'backend_user', :'backend_pass')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'backend_user');
\gexec

SELECT format('CREATE ROLE %I LOGIN PASSWORD %L', :'ai_worker_user', :'ai_worker_pass')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'ai_worker_user');
\gexec

-- Права на подключение к БД
SELECT format('GRANT CONNECT ON DATABASE %I TO %I, %I, %I', current_database(), :'freqtrade_user', :'backend_user', :'ai_worker_user');
\gexec

-- freqtrade_user: владелец / RW только на схему freqtrade
SELECT format('ALTER SCHEMA freqtrade OWNER TO %I', :'freqtrade_user');
\gexec
SELECT format('GRANT USAGE, CREATE ON SCHEMA freqtrade TO %I', :'freqtrade_user');
\gexec
SELECT format('ALTER ROLE %I SET search_path TO freqtrade', :'freqtrade_user');
\gexec

-- backend_user: строго READ-ONLY на схему freqtrade, RW на схему app
SELECT format('GRANT USAGE ON SCHEMA freqtrade TO %I', :'backend_user');
\gexec
SELECT format('GRANT SELECT ON ALL TABLES IN SCHEMA freqtrade TO %I', :'backend_user');
\gexec
SELECT format('GRANT SELECT ON ALL SEQUENCES IN SCHEMA freqtrade TO %I', :'backend_user');
\gexec
SELECT format('ALTER DEFAULT PRIVILEGES FOR ROLE %I IN SCHEMA freqtrade GRANT SELECT ON TABLES TO %I', :'freqtrade_user', :'backend_user');
\gexec
SELECT format('ALTER DEFAULT PRIVILEGES FOR ROLE %I IN SCHEMA freqtrade GRANT SELECT ON SEQUENCES TO %I', :'freqtrade_user', :'backend_user');
\gexec

SELECT format('GRANT USAGE ON SCHEMA app TO %I', :'backend_user');
\gexec
SELECT format('ALTER ROLE %I SET search_path TO app, freqtrade', :'backend_user');
\gexec

-- ai_worker_user: строго READ-ONLY на схему freqtrade, RW на схему app
SELECT format('GRANT USAGE ON SCHEMA freqtrade TO %I', :'ai_worker_user');
\gexec
SELECT format('GRANT SELECT ON ALL TABLES IN SCHEMA freqtrade TO %I', :'ai_worker_user');
\gexec
SELECT format('ALTER DEFAULT PRIVILEGES FOR ROLE %I IN SCHEMA freqtrade GRANT SELECT ON TABLES TO %I', :'freqtrade_user', :'ai_worker_user');
\gexec

SELECT format('GRANT USAGE ON SCHEMA app TO %I', :'ai_worker_user');
\gexec
SELECT format('ALTER ROLE %I SET search_path TO app, freqtrade', :'ai_worker_user');
\gexec
EOSQL
