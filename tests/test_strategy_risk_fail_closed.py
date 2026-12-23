from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

pytest.importorskip("freqtrade")
strategy_path = Path("/freqtrade/user_data/strategies")
if not strategy_path.is_dir():
    strategy_path = Path(__file__).resolve().parents[1] / "services/freqtrade/user_data/strategies"
sys.path.insert(0, str(strategy_path))
from DualRegimeBasketStrategy import DualRegimeBasketStrategy  # noqa: E402
from freqtrade.enums import RunMode  # noqa: E402
from tradeai_shared.risk_context_contract import risk_config_fingerprint, risk_state_fingerprint  # noqa: E402


def test_entry_blocked_when_portfolio_risk_inputs_are_unverified():
    strategy = object.__new__(DualRegimeBasketStrategy)
    strategy.dp = None
    strategy.config = {"exchange": {"pair_whitelist": ["BTC/USDT"]}}
    strategy._fetch_runtime_settings = lambda: {
        "kill_switch_active": False,
        "dry_run_entries_enabled": True,
        "max_open_trades": 20,
        "max_daily_loss_pct": 3,
        "max_drawdown_pct": 10,
    }
    with patch("DualRegimeBasketStrategy.Trade.get_open_trades", return_value=[]):
        assert not strategy.confirm_trade_entry(
            "BTC/USDT", "limit", 0.001, 60000, "GTC",
            datetime.now(timezone.utc), "sweep_4h", "long",
        )


def test_ai_entries_share_sweep_sleeve_limit():
    strategy = object.__new__(DualRegimeBasketStrategy)
    strategy.dp = None
    open_trades = [SimpleNamespace(enter_tag=f"ai_{n}") for n in range(1, 10)]
    open_trades.append(SimpleNamespace(enter_tag="sweep_4h"))
    with patch("DualRegimeBasketStrategy.Trade.get_open_trades", return_value=open_trades):
        assert not strategy.confirm_trade_entry(
            "BTC/USDT", "limit", 0.001, 60000, "GTC",
            datetime.now(timezone.utc), "ai_22", "long",
        )


def test_confirm_trade_entry_rounds_amount_to_exchange_step_without_relaxing_rate_or_min():
    now = datetime.now(timezone.utc)
    last_4h_open = pd.Timestamp(now).floor("4h") - pd.Timedelta(hours=4)
    cfg = {
        "dry_run": True,
        "trading_mode": "spot",
        "stake_currency": "USDT",
        "timeframe": "4h",
        "dry_run_wallet": 1000,
        "stake_amount": 50,
        "fee": 0.001,
        "max_open_trades": 20,
        "tradable_balance_ratio": 0.99,
        "exchange": {"name": "bybit", "pair_whitelist": ["BTC/USDT"]},
    }
    wallets = {"USDT": {"free": 1000.0, "used": 0.0, "balance": 1000.0}}
    ctx = {
        "id": 99,
        "environment": "dry_run",
        "observed_at": (now - timedelta(seconds=10)).isoformat(),
        "expires_at": (now + timedelta(seconds=45)).isoformat(),
        "state_fingerprint": risk_state_fingerprint(wallets, []),
        "config_fingerprint": risk_config_fingerprint(cfg, ["BTC/USDT"]),
        "data_ready": True,
        "equity_quote": 1000.0,
        "exposure_quote": 0.0,
        "daily_loss_pct": 0.0,
        "drawdown_pct": 0.0,
        "reasons": [],
        "instruments": {
            "BTC/USDT": {
                "pair": "BTC/USDT",
                "price_step": "0.1",
                "amount_step": "0.000001",
                "min_amount": "0.000001",
                "min_notional": "5",
                "observed_at": (now - timedelta(seconds=10)).isoformat(),
            }
        },
        "spreads": {"BTC/USDT": {"spread_pct": 0.01, "observed_at": (now - timedelta(seconds=10)).isoformat()}},
    }
    strategy = object.__new__(DualRegimeBasketStrategy)
    strategy.config = cfg
    strategy.timeframe = "4h"
    strategy.dp = SimpleNamespace(
        runmode=RunMode.DRY_RUN,
        current_whitelist=lambda: ["BTC/USDT"],
        get_analyzed_dataframe=lambda *_: (pd.DataFrame({"date": [last_4h_open]}), None),
    )
    strategy.wallets = SimpleNamespace(
        get_all_balances=lambda: {"USDT": SimpleNamespace(free=1000.0, used=0.0, total=1000.0)}
    )
    strategy._fetch_runtime_settings = lambda: {
        "kill_switch_active": False,
        "dry_run_entries_enabled": True,
        "max_open_trades": 20,
        "max_daily_loss_pct": 3.0,
        "max_drawdown_pct": 10.0,
        "ai_signal_mode": "veto",
    }
    strategy._fetch_risk_context = lambda: ctx
    strategy._record_entry_decision = lambda **_kwargs: None

    unrounded_amount = 50.0 / 60814.2
    with patch("DualRegimeBasketStrategy.Trade.get_open_trades", return_value=[]):
        assert strategy.confirm_trade_entry(
            "BTC/USDT", "limit", unrounded_amount, 60814.2, "GTC", now, "sweep_4h", "long",
        )
        # Неверный шаг цены (0.05 при price_step=0.1) по-прежнему отклоняется
        assert not strategy.confirm_trade_entry(
            "BTC/USDT", "limit", unrounded_amount, 60814.25, "GTC", now, "sweep_4h", "long",
        )
        # Объём ниже min_notional (5 USDT) по-прежнему отклоняется
        assert not strategy.confirm_trade_entry(
            "BTC/USDT", "limit", 0.00001, 60814.2, "GTC", now, "sweep_4h", "long",
        )
