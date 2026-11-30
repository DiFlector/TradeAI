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


def run_worker() -> int:
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    mode = os.getenv("TRADEAI_ENV", "dry_run")
    interval = int(os.getenv("AI_WORKER_HEARTBEAT_SECS", "15"))
    engine = get_engine()
    logger.info("Запуск ai-worker (mode=%s, interval=%ss, без торговых прав)", mode, interval)

    while RUNNING:
        try:
            write_heartbeat(engine, mode=mode, interval=interval)
        except Exception as exc:
            logger.error("Ошибка записи heartbeat в PostgreSQL: %s", type(exc).__name__)
        for _ in range(interval):
            if not RUNNING:
                break
            time.sleep(1)

    logger.info("ai-worker остановлен.")
    return 0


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
    parser = argparse.ArgumentParser(description="tradeAI AI/Research Worker")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("worker", help="Запустить фоновый heartbeat-воркер исследований")

    chk = sub.add_parser("check-ohlcv", help="Проверить OHLCV-файл и записать отчёт в Postgres")
    chk.add_argument("--file", required=True, help="Путь к OHLCV-файлу (.feather/.parquet/.json/.csv)")
    chk.add_argument("--exchange", default="bybit")
    chk.add_argument("--pair", default="BTC/USDT")
    chk.add_argument("--timeframe", default="15m")
    chk.add_argument("--timeframe-minutes", type=int, default=15)

    args = parser.parse_args()

    if args.command == "worker":
        return run_worker()
    if args.command == "check-ohlcv":
        return run_check_ohlcv(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
