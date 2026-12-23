-- Права сборщика риск-контекста на непрерывное сопровождение подтверждённой базы Bybit dry-run:
-- продление coverage_end, обновление peak_equity, фиксация дневной границы 00:00 МСК
-- и автоматический сброс continuous_history_verified при разрыве во время открытых позиций.
-- Сборщик никогда не инициализирует новую базу самостоятельно при пустой таблице.
GRANT INSERT, UPDATE ON app.dry_run_equity_baselines TO :"backend_user";
GRANT USAGE, SELECT ON SEQUENCE app.dry_run_equity_baselines_id_seq TO :"backend_user";
