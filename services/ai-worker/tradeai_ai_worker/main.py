from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tradeai.ai_worker")

HEARTBEAT_FILE = Path("/tmp/ai_worker_heartbeat")
RUNNING = True


def _handle_stop(signum: int, _frame: object) -> None:
    global RUNNING
    logger.info("Получен сигнал %s, завершаю ai-worker...", signum)
    RUNNING = False


def get_engine() -> Engine:
    db_url = os.environ["DATABASE_URL"]
    return create_engine(db_url, pool_pre_ping=True)


def _check_freqtrade_ping() -> str:
    url = os.getenv("FREQTRADE_PING_URL", "http://freqtrade:8080/api/v1/ping")
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            return "healthy" if resp.status == 200 else f"http_{resp.status}"
    except Exception:
        return "offline"


def _scan_ohlcv_datasets() -> list[dict[str, object]]:
    data_dir = Path(os.getenv("DATA_DIR", "/data"))
    if not data_dir.exists():
        return []
    found: list[dict[str, object]] = []
    for f in sorted(data_dir.rglob("*.feather")):
        stat = f.stat()
        found.append(
            {
                "file": f.name,
                "size_bytes": stat.st_size,
                "mtime_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    return found


def write_heartbeat(engine: Engine, mode: str, interval: int) -> None:
    now = datetime.now(timezone.utc)
    ft_status = _check_freqtrade_ping()
    datasets = _scan_ohlcv_datasets()
    details = {
        "heartbeat_interval_secs": interval,
        "artifacts_dir": os.getenv("ARTIFACTS_DIR", "/artifacts"),
        "role": "research_and_data_quality_only",
        "freqtrade_ping": ft_status,
        "datasets_count": len(datasets),
        "datasets": datasets[:5],
    }
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO app.service_heartbeats (service_name, status, version, mode, details, updated_at)
                VALUES (:service_name, :status, :version, :mode, CAST(:details AS jsonb), NOW())
                ON CONFLICT (service_name)
                DO UPDATE SET
                    status = EXCLUDED.status,
                    version = EXCLUDED.version,
                    mode = EXCLUDED.mode,
                    details = EXCLUDED.details,
                    updated_at = NOW()
                """
            ),
            {
                "service_name": "ai-worker",
                "status": "healthy",
                "version": "0.1.0",
                "mode": mode,
                "details": json.dumps(details),
            },
        )
    HEARTBEAT_FILE.write_text(now.isoformat(), encoding="utf-8")


def _drain_news_trade_events(engine: Engine, *, config_path: str, max_items: int = 10) -> int:
    """Обрабатывает очередь торговых событий новостей без задержки между запросами."""
    from tradeai_ai_worker.news_trade_events import run_news_trade_event

    processed = 0
    for _ in range(max_items):
        if not RUNNING:
            break
        if not run_news_trade_event(engine, config_path=config_path):
            break
        processed += 1
    return processed


def _drain_news_advisory(engine: Engine, *, config_path: str, max_items: int = 5) -> int:
    """Обрабатывает очередь справочного анализа новостей пакетами пока воркер активен."""
    from tradeai_ai_worker.news_advisory import run_news_advisory

    processed = 0
    for _ in range(max_items):
        if not RUNNING:
            break
        if not run_news_advisory(engine, config_path=config_path):
            break
        processed += 1
    return processed


def _refresh_scan_before_analysis(engine: Engine, *, config_path: str, timeframe: str) -> bool:
    """Обновляет скан и проверяет Watchlist перед автоанализом; при ошибке возвращает False."""
    try:
        from tradeai_ai_worker.ai_analyzer import evaluate_active_watchlist
        from tradeai_ai_worker.market_scanner import run_market_scan

        _, items = run_market_scan(engine, config_path=config_path, timeframe=timeframe)
        if not items:
            logger.warning("Предварительный скан перед AI-автоанализом вернул пустой результат.")
            return False
        evaluate_active_watchlist(engine, timeframe=timeframe)
        return True
    except Exception as exc:
        logger.error("Ошибка предварительного скана перед AI-автоанализом: %s", exc)
        return False


def run_worker() -> int:
    from concurrent.futures import ThreadPoolExecutor

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    mode = os.getenv("TRADEAI_ENV", "dry_run")
    interval = int(os.getenv("AI_WORKER_HEARTBEAT_SECS", "15"))
    scanner_interval = int(os.getenv("AI_SCANNER_INTERVAL_SECS", "600"))
    scanner_timeframe = os.getenv("AI_SCANNER_TIMEFRAME", "4h")
    news_interval = int(os.getenv("AI_NEWS_INTERVAL_SECS", "300"))
    daily_global_msk_hour = int(os.getenv("AI_DAILY_GLOBAL_MSK_HOUR", "9"))
    daily_global_model = os.getenv("GEMINI_DAILY_GLOBAL_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    from tradeai_shared.llm_client import resolve_gemini_fallback_chain

    daily_chain = " -> ".join([daily_global_model, *resolve_gemini_fallback_chain(daily_global_model)])
    config_path = os.getenv("FREQTRADE_CONFIG_PATH", "/configs/dry_run/freqtrade.config.json")
    engine = get_engine()
    logger.info(
        "Запуск ai-worker (mode=%s, heartbeat=%ss, scanner=%ss tf=%s, news=%ss, "
        "global_daily=%02d:00 МСК [%s, 7д/нед], 4h-candle-aligned auto-AI, без торговых прав)",
        mode,
        interval,
        scanner_interval,
        scanner_timeframe,
        news_interval,
        daily_global_msk_hour,
        daily_chain,
    )

    last_scan_mono = 0.0
    last_news_mono = 0.0
    last_tg_mono = 0.0
    last_4h_slot_key: str | None = None
    last_daily_global_date_msk: str | None = None
    last_recheck_mono = 0.0
    last_prescan_retry_mono = 0.0
    analysis_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="auto-analysis")
    analysis_future = None
    advisory_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="news-advisory")
    prices_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="news-prices")
    news_event_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="news-event")
    news_probe_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="news-probe")
    advisory_future = None
    prices_future = None
    news_event_future = None
    news_probe_future = None
    last_advisory_mono = 0.0
    last_prices_mono = 0.0
    last_news_event_mono = 0.0
    last_news_probe_mono = 0.0
    advisory_interval = max(1, int(os.getenv("AI_NEWS_ADVISORY_INTERVAL_SECS", "15")))
    news_event_interval = max(1, int(os.getenv("AI_NEWS_EVENT_INTERVAL_SECS", "5")))
    advisory_enabled = os.getenv("AI_NEWS_ADVISORY_ENABLED", "true").lower() in ("1", "true", "yes")
    while RUNNING:
        try:
            write_heartbeat(engine, mode=mode, interval=interval)
        except Exception as exc:
            logger.error("Ошибка записи heartbeat в PostgreSQL: %s", type(exc).__name__)

        # 1. Проверяем внеплановые запросы сканера от оператора (POST /api/v1/scanner/run)
        if Path(config_path).is_file():
            try:
                from tradeai_ai_worker.market_scanner import (
                    claim_requested_scan_run,
                    run_market_scan,
                )

                claimed = claim_requested_scan_run(engine)
                if claimed is not None:
                    req_run_id, req_tf = claimed
                    run_market_scan(
                        engine,
                        config_path=config_path,
                        timeframe=req_tf,
                        existing_run_id=req_run_id,
                    )
                    last_scan_mono = time.monotonic()
            except Exception as exc:
                logger.error("Ошибка обработки ручного запроса Market Scanner: %s", exc)

        # 2. Плановый цикл Market Scanner + бесплатная проверка Watchlist
        now_mono = time.monotonic()
        if scanner_interval > 0 and Path(config_path).is_file() and (
            last_scan_mono == 0.0 or (now_mono - last_scan_mono) >= scanner_interval
        ):
            try:
                from tradeai_ai_worker.ai_analyzer import evaluate_active_watchlist
                from tradeai_ai_worker.market_scanner import run_market_scan

                run_market_scan(engine, config_path=config_path, timeframe=scanner_timeframe)
                evaluate_active_watchlist(engine, timeframe=scanner_timeframe)
            except Exception as exc:
                logger.error("Ошибка планового Market Scanner: %s", exc)
            finally:
                last_scan_mono = time.monotonic()

        # 3. Плановый цикл News & Sentiment Engine
        if news_interval > 0 and (
            last_news_mono == 0.0 or (time.monotonic() - last_news_mono) >= news_interval
        ):
            try:
                from tradeai_ai_worker.news_engine import run_news_sync

                run_news_sync(engine)
            except Exception as exc:
                logger.error("Ошибка планового News Engine: %s", exc)
            finally:
                last_news_mono = time.monotonic()

        # Справочные оценки и последующие цены не влияют на риск-гейт; события проверяются отдельно ниже.
        if advisory_future is not None and advisory_future.done():
            try:
                advisory_future.result()
            except Exception as exc:
                logger.error("Ошибка справочного анализа новостей: %s", type(exc).__name__)
            advisory_future = None
        if prices_future is not None and prices_future.done():
            try:
                prices_future.result()
            except Exception as exc:
                logger.error("Ошибка проверки цен после новостей: %s", type(exc).__name__)
            prices_future = None
        if (
            advisory_enabled
            and advisory_future is None
            and news_event_future is None
            and (time.monotonic() - last_advisory_mono) >= advisory_interval
        ):
            advisory_future = advisory_pool.submit(_drain_news_advisory, engine, config_path=config_path)
            last_advisory_mono = time.monotonic()
        if advisory_enabled and prices_future is None and (time.monotonic() - last_prices_mono) >= 60:
            from tradeai_ai_worker.news_advisory import run_price_observations
            prices_future = prices_pool.submit(run_price_observations, engine)
            last_prices_mono = time.monotonic()

        # Отдельный компактный разбор событий для риска только в dry-run;
        # запрос к модели не задерживает heartbeat и защитные выходы Freqtrade.
        for future, name in ((news_event_future, "оценки новостного риска"), (news_probe_future, "проверки Qwen")):
            if future is not None and future.done():
                try:
                    future.result()
                except Exception as exc:
                    logger.error("Ошибка %s: %s", name, type(exc).__name__)
        if news_event_future is not None and news_event_future.done():
            news_event_future = None
        if news_probe_future is not None and news_probe_future.done():
            news_probe_future = None
        if mode == "dry_run" and news_probe_future is None and (time.monotonic() - last_news_probe_mono) >= 60:
            from tradeai_ai_worker.news_trade_events import probe_news_event_model
            news_probe_future = news_probe_pool.submit(probe_news_event_model, engine)
            last_news_probe_mono = time.monotonic()
        if mode == "dry_run" and news_event_future is None and (time.monotonic() - last_news_event_mono) >= news_event_interval:
            news_event_future = news_event_pool.submit(_drain_news_trade_events, engine, config_path=config_path)
            last_news_event_mono = time.monotonic()

        # 4. Расписание AI-автоанализа (7 дней в неделю):
        #    (а) 1 глобальный глубокий сбор в спокойное время (по умолчанию 09:00 МСК) — Топ-5 пар + Watchlist + новости
        #        (gemini-4-hydrogen -> gemini-3.8-flash -> gemini-3.5-flash-lite)
        #    (б) каждые 4 часа сразу после закрытия 4h свечи (00:01, 04:01, 08:01, 12:01, 16:01, 20:01 UTC) — Топ-3 пары
        #        (5 попыток gemini-3.8-flash -> fallback 3.5-flash-lite)
        now_utc = datetime.now(timezone.utc)
        from zoneinfo import ZoneInfo

        now_msk = now_utc.astimezone(ZoneInfo("Europe/Moscow"))
        today_msk = now_msk.date().isoformat()

        if analysis_future is not None and analysis_future.done():
            try:
                analysis_future.result()
            except Exception as exc:
                logger.error("Ошибка фонового AI-анализа: %s", exc)
            analysis_future = None

        if (
            now_msk.hour == daily_global_msk_hour
            and last_daily_global_date_msk != today_msk
            and analysis_future is None
            and Path(config_path).is_file()
            and (last_prescan_retry_mono == 0.0 or (time.monotonic() - last_prescan_retry_mono) >= 60.0)
        ):
            if _refresh_scan_before_analysis(engine, config_path=config_path, timeframe=scanner_timeframe):
                last_scan_mono = time.monotonic()
                last_prescan_retry_mono = 0.0
                try:
                    from tradeai_ai_worker.ai_analyzer import run_scheduled_auto_analysis

                    logger.info(
                        "Запуск глобального суточного AI-сбора (%02d:00 МСК, model=%s, 7д/нед)...",
                        daily_global_msk_hour,
                        daily_global_model,
                    )
                    analysis_future = analysis_pool.submit(
                        run_scheduled_auto_analysis,
                        engine,
                        timeframe=scanner_timeframe,
                        max_pairs=5,
                        model=daily_global_model,
                    )
                    last_daily_global_date_msk = today_msk
                except Exception as exc:
                    logger.error("Ошибка глобального суточного AI-сбора: %s", exc)
                    last_daily_global_date_msk = today_msk
            else:
                last_prescan_retry_mono = time.monotonic()

        slot_4h_hour = (now_utc.hour // 4) * 4
        slot_4h_key = f"{now_utc.date().isoformat()}-{slot_4h_hour:02d}"
        # Запускаем после +1 мин от закрытия 4h свечи с гарантированным свежим сканом
        in_4h_trigger_window = (now_utc.hour % 4 == 0 and now_utc.minute >= 1) or (now_utc.hour % 4 > 0)
        if (
            in_4h_trigger_window
            and last_4h_slot_key != slot_4h_key
            and analysis_future is None
            and Path(config_path).is_file()
            and (last_prescan_retry_mono == 0.0 or (time.monotonic() - last_prescan_retry_mono) >= 60.0)
        ):
            if _refresh_scan_before_analysis(engine, config_path=config_path, timeframe=scanner_timeframe):
                last_scan_mono = time.monotonic()
                last_prescan_retry_mono = 0.0
                try:
                    from tradeai_ai_worker.ai_analyzer import run_scheduled_auto_analysis

                    logger.info("Запуск 4ч AI-автоанализа под закрытие свечи (slot=%s UTC)...", slot_4h_key)
                    analysis_future = analysis_pool.submit(
                        run_scheduled_auto_analysis,
                        engine,
                        timeframe=scanner_timeframe,
                        max_pairs=3,
                    )
                    last_4h_slot_key = slot_4h_key
                except Exception as exc:
                    logger.error("Ошибка 4ч AI-автоанализа: %s", exc)
                    last_4h_slot_key = slot_4h_key
            else:
                last_prescan_retry_mono = time.monotonic()

        # Очередь событий не удерживает сканер и heartbeat во время сетевых LLM вызовов.
        if analysis_future is None and (time.monotonic() - last_recheck_mono) >= 60:
            from tradeai_ai_worker.ai_analyzer import run_watchlist_auto_analysis
            analysis_future = analysis_pool.submit(run_watchlist_auto_analysis, engine, timeframe=scanner_timeframe)
            last_recheck_mono = time.monotonic()

        # 5. Единый цикл Telegram-уведомлений (раз в 60 секунд)
        if (time.monotonic() - last_tg_mono) >= 60.0:
            try:
                from tradeai_ai_worker.telegram_notifier import poll_and_dispatch_alerts

                poll_and_dispatch_alerts(engine)
            except Exception as exc:
                logger.error("Ошибка цикла Telegram-уведомлений: %s", exc)
            finally:
                last_tg_mono = time.monotonic()

        for _ in range(interval):
            if not RUNNING:
                break
            time.sleep(1)

    logger.info("ai-worker остановлен.")
    analysis_pool.shutdown(wait=False, cancel_futures=True)
    advisory_pool.shutdown(wait=False, cancel_futures=True)
    prices_pool.shutdown(wait=False, cancel_futures=True)
    news_event_pool.shutdown(wait=False, cancel_futures=True)
    news_probe_pool.shutdown(wait=False, cancel_futures=True)
    return 0


def run_scanner_cli(args: argparse.Namespace) -> int:
    from tradeai_ai_worker.market_scanner import run_market_scan

    engine = get_engine()
    run_id, items = run_market_scan(
        engine,
        config_path=args.config,
        timeframe=args.timeframe,
    )
    logger.info("CLI run-scanner: run_id=%s scanned=%s", run_id, len(items))
    return 0 if items else 1


def run_fetch_news_cli() -> int:
    from tradeai_ai_worker.news_engine import run_news_sync

    engine = get_engine()
    fetched, inserted, high_triggered = run_news_sync(engine)
    logger.info(
        "CLI fetch-news: fetched=%s inserted=%s high_triggered=%s",
        fetched,
        inserted,
        high_triggered,
    )
    return 0 if fetched > 0 else 1


def run_test_telegram_cli() -> int:
    from tradeai_ai_worker.telegram_notifier import send_notification
    from tradeai_shared.analytics_schemas import NotificationEvent

    engine = get_engine()
    ev = NotificationEvent(
        category="critical",
        dedup_key=f"manual_test:{int(time.time())}",
        title="Тестовое уведомление TradeAI",
        body="Единый Telegram-бот подключён (Dry-Run · Bybit Spot). Алерты сделок, новостей, AI и рисков активны.",
    )
    st = send_notification(engine, ev, cooldown_minutes=0, quiet_hours_enabled=False)
    logger.info("CLI test-telegram: status=%s", st)
    return 0 if st == "sent" else 1


def run_check_ohlcv(args: argparse.Namespace) -> int:
    from tradeai_ai_worker.data_quality import (
        evaluate_ohlcv_dataframe,
        load_ohlcv_file,
        save_data_quality_report,
    )

    dataset_path = Path(args.file)
    if not dataset_path.is_file():
        logger.error("Файл OHLCV не найден: %s", dataset_path)
        return 1

    df = load_ohlcv_file(dataset_path)
    result = evaluate_ohlcv_dataframe(df, timeframe_minutes=args.timeframe_minutes)
    engine = get_engine()
    report_id = save_data_quality_report(
        engine,
        exchange=args.exchange,
        pair=args.pair,
        timeframe=args.timeframe,
        dataset_path=dataset_path,
        result=result,
    )
    logger.info(
        "Отчёт качества #%s сохранён: pair=%s tf=%s rows=%s missing=%s dup=%s invalid=%s passed=%s",
        report_id,
        args.pair,
        args.timeframe,
        result.row_count,
        result.missing_candles,
        result.duplicate_candles,
        result.invalid_ohlcv_rows,
        result.passed,
    )
    return 0 if result.passed else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="TradeAI AI/Research Worker")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("worker", help="Запустить фоновый heartbeat-воркер исследований")

    chk = sub.add_parser("check-ohlcv", help="Проверить OHLCV-файл и записать отчёт в Postgres")
    chk.add_argument("--file", required=True, help="Путь к OHLCV-файлу (.feather/.parquet/.json/.csv)")
    chk.add_argument("--exchange", default="bybit")
    chk.add_argument("--pair", default="BTC/USDT")
    chk.add_argument("--timeframe", default="15m")
    chk.add_argument("--timeframe-minutes", type=int, default=15)

    scn = sub.add_parser("run-scanner", help="Выполнить скан 20 пар Bybit Spot и записать в Postgres")
    scn.add_argument("--config", default=os.getenv("FREQTRADE_CONFIG_PATH", "/configs/dry_run/freqtrade.config.json"))
    scn.add_argument("--timeframe", default=os.getenv("AI_SCANNER_TIMEFRAME", "4h"))

    sub.add_parser("fetch-news", help="Собрать новости (Fear & Greed, Bybit, RSS) и записать в Postgres")
    sub.add_parser("test-telegram", help="Отправить тестовое уведомление в Telegram")

    args = parser.parse_args()

    if args.command == "worker":
        return run_worker()
    if args.command == "check-ohlcv":
        return run_check_ohlcv(args)
    if args.command == "run-scanner":
        return run_scanner_cli(args)
    if args.command == "fetch-news":
        return run_fetch_news_cli()
    if args.command == "test-telegram":
        return run_test_telegram_cli()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
