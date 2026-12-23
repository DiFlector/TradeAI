from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("freqtrade")
strategy_path = Path("/freqtrade/user_data/strategies")
if not strategy_path.is_dir():
    strategy_path = Path(__file__).resolve().parents[1] / "services/freqtrade/user_data/strategies"
sys.path.insert(0, str(strategy_path))
from AIAssistedDualRegimeStrategy import AIAssistedDualRegimeStrategy  # noqa: E402
from freqtrade.enums import RunMode  # noqa: E402
from tradeai_shared.news_event_policy import NEWS_EVENT_MODEL, NEWS_EVENT_VERSION  # noqa: E402


def build():
    now = datetime.now(timezone.utc)
    strategy = object.__new__(AIAssistedDualRegimeStrategy)
    strategy.dp = SimpleNamespace(runmode=RunMode.DRY_RUN)
    strategy.config = {"dry_run": True, "trading_mode": "spot"}
    trade = SimpleNamespace(open_date_utc=now - timedelta(hours=2))
    signal = {"symbol": "ETH/USDT", "news_id": 42, "event": "hack", "model": NEWS_EVENT_MODEL,
              "analysis_version": NEWS_EVENT_VERSION, "evidence_quote": "ETH stolen in a hack",
              "published_at": (now-timedelta(hours=1)).isoformat(),
              "received_at": (now-timedelta(minutes=55)).isoformat(),
              "assessed_at": (now-timedelta(minutes=50)).isoformat()}
    strategy._news_exit_cache = {"state": "ready", "evaluated_at": (now-timedelta(seconds=5)).isoformat(),
                                 "expires_at": (now+timedelta(seconds=30)).isoformat(), "exit_signals": [signal]}
    return strategy, trade, now, signal


def execute(strategy, trade, now, base=None):
    with patch("DualRegimeBasketStrategy.DualRegimeBasketStrategy.custom_exit", return_value=base):
        return strategy.custom_exit("ETH/USDT", trade, now, 100, -0.02)


def test_fresh_valid_qwen_event_can_close_virtual_position():
    strategy, trade, now, _ = build()
    assert execute(strategy, trade, now) == "news_qwen_42"


@pytest.mark.parametrize("mutation", ["live", "backtest", "unsafe_config", "wrong_pair", "wrong_model", "wrong_version",
                                      "future", "stale", "too_old", "prior_analysis", "unknown_state", "missing_evidence"])
def test_untrusted_or_unavailable_news_never_forces_exit(mutation):
    strategy, trade, now, signal = build()
    if mutation == "live": strategy.dp.runmode = RunMode.LIVE
    if mutation == "backtest": strategy.dp.runmode = RunMode.BACKTEST
    if mutation == "unsafe_config": strategy.config["dry_run"] = False
    if mutation == "wrong_pair": signal["symbol"] = "BTC/USDT"
    if mutation == "wrong_model": signal["model"] = "qwen2.5:3b"
    if mutation == "wrong_version": signal["analysis_version"] = "legacy"
    if mutation == "future": signal["assessed_at"] = (now+timedelta(minutes=1)).isoformat()
    if mutation == "stale": strategy._news_exit_cache["expires_at"] = (now-timedelta(seconds=1)).isoformat()
    if mutation == "too_old": signal["published_at"] = (now-timedelta(hours=7)).isoformat()
    if mutation == "prior_analysis": trade.open_date_utc = now-timedelta(minutes=1)
    if mutation == "unknown_state": strategy._news_exit_cache["state"] = "unavailable"
    if mutation == "missing_evidence": signal["evidence_quote"] = ""
    assert execute(strategy, trade, now) is None


def test_normal_exit_is_never_suppressed_by_news_failures():
    strategy, trade, now, _ = build()
    strategy._news_exit_cache = None
    assert execute(strategy, trade, now, base="time_stop_96h") == "time_stop_96h"
