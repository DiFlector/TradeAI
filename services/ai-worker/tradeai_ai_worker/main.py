from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import time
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


def write_heartbeat(engine: Engine, mode: str, interval: int) -> None:
    now = datetime.now(timezone.utc)
    details = {
        "heartbeat_interval_secs": interval,
        "artifacts_dir": os.getenv("ARTIFACTS_DIR", "/artifacts"),
        "role": "research_and_data_quality_only",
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


def main() -> int:
    parser = argparse.ArgumentParser(description="tradeAI AI/Research Worker")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("worker", help="Запустить фоновый heartbeat-воркер исследований")
    args = parser.parse_args()

    if args.command == "worker":
        return run_worker()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
