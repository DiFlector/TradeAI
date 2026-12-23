from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

pytest.importorskip("freqtrade")
strategy_path = Path("/freqtrade/user_data/strategies")
if not strategy_path.is_dir():
    strategy_path = Path(__file__).resolve().parents[1] / "services/freqtrade/user_data/strategies"
sys.path.insert(0, str(strategy_path))
from AIAssistedDualRegimeStrategy import AIAssistedDualRegimeStrategy  # noqa: E402


@pytest.mark.integration
def test_ai_signal_claim_survives_restart_and_is_atomic():
    url = os.getenv("TRADEAI_IDEMPOTENCY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Требуется отдельная тестовая PostgreSQL БД")
    assert make_url(url).database.startswith("tradeai_test_ai_claim_")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE SCHEMA freqtrade"))
            conn.execute(text("CREATE TABLE freqtrade.ai_signal_consumptions(analysis_id bigint primary key, pair text not null, claimed_at timestamptz not null default now())"))
        strategy = object.__new__(AIAssistedDualRegimeStrategy)
        with patch("AIAssistedDualRegimeStrategy.Trade.session", SimpleNamespace(get_bind=lambda: engine), create=True), patch("AIAssistedDualRegimeStrategy.Trade.get_trades_proxy", return_value=[]):
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(lambda _: strategy._claim_ai_signal("BTC/USDT", 42), range(8)))
            assert results.count(True) == 1
            restarted = object.__new__(AIAssistedDualRegimeStrategy)
            assert restarted._ai_signal_used("BTC/USDT", 42)
            assert not restarted._claim_ai_signal("BTC/USDT", 42)
    finally:
        engine.dispose()
