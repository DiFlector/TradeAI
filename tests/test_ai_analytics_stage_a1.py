from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from tradeai_ai_worker.market_scanner import load_whitelist_pairs, score_pair_snapshot
from tradeai_ai_worker.ta_engine import compute_ta_snapshot, drop_unclosed_candles
from tradeai_backend.main import app


def _make_ohlcv(n: int = 220, *, start_price: float = 100.0, drift: float = 0.25) -> pd.DataFrame:
    base_ts = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    price = start_price
    for i in range(n):
        ts = base_ts + timedelta(hours=4 * i)
        o = price
        c = max(1.0, o + drift + 0.1 * np.sin(i / 3.0))
        h = max(o, c) + 0.4
        l = min(o, c) - 0.35
        v = 1000.0 + (i % 5) * 50.0
        rows.append({"date": ts, "open": o, "high": h, "low": l, "close": c, "volume": v})
        price = c
    return pd.DataFrame(rows)


def test_drop_unclosed_candles_filters_forming_bar() -> None:
    df = _make_ohlcv(40)
    last_open = df["date"].iloc[-1].to_pydatetime()
    # Текущее время на 2 часа позже открытия последней 4h свечи -> свеча ещё не закрыта
    now_mid_bar = last_open + timedelta(hours=2)
    closed = drop_unclosed_candles(df, timeframe_minutes=240, now_utc=now_mid_bar)
    assert len(closed) == 39
    assert closed["date"].iloc[-1] == df["date"].iloc[-2]


def test_ta_engine_strictly_causal_no_lookahead() -> None:
    df_full = _make_ohlcv(240, start_price=100.0, drift=0.15)
    cutoff_idx = 200
    cutoff_close_ts = df_full["date"].iloc[cutoff_idx - 1].to_pydatetime() + timedelta(hours=4)

    snap_prefix = compute_ta_snapshot(
        df_full.iloc[:cutoff_idx].copy(),
        timeframe="4h",
        now_utc=cutoff_close_ts,
    )

    # Агрессивно меняем будущее после cutoff_idx
    df_mutated = df_full.copy()
    df_mutated.loc[cutoff_idx:, ["open", "high", "low", "close"]] *= 10.0
    df_mutated.loc[cutoff_idx:, "volume"] *= 50.0

    snap_with_future = compute_ta_snapshot(
        df_mutated,
        timeframe="4h",
        now_utc=cutoff_close_ts,
    )

    assert snap_prefix.close == snap_with_future.close
    assert snap_prefix.market_regime == snap_with_future.market_regime
    assert snap_prefix.indicators == snap_with_future.indicators
    assert snap_prefix.levels == snap_with_future.levels
    assert snap_prefix.signals == snap_with_future.signals


def test_ta_engine_and_scanner_detect_uptrend_breakout_volume_spike() -> None:
    df = _make_ohlcv(220, start_price=100.0, drift=0.35)
    # Сильный пробой и аномальный объём на последней закрытой свече
    df.loc[df.index[-1], "close"] = float(df["high"].iloc[-21:-1].max()) + 3.0
    df.loc[df.index[-1], "high"] = float(df["close"].iloc[-1]) + 0.5
    df.loc[df.index[-1], "volume"] = 8000.0

    ta = compute_ta_snapshot(df, timeframe="4h")
    assert ta.market_regime == "uptrend"
    assert ta.signals["bullish_breakout"] is True
    assert ta.signals["volume_spike"] is True

    scored = score_pair_snapshot(
        "SOL/USDT",
        timeframe="4h",
        ta=ta,
        ticker={"last_price": ta.close, "change_24h_pct": 4.2, "volume_24h_usdt": 120_000_000.0, "spread_pct": 0.03},
    )
    assert scored.score >= 75.0
    assert "breakout" in scored.tags
    assert "volume_spike" in scored.tags
    assert len(scored.reasons) >= 2


def test_scanner_penalizes_wide_spread_and_low_liquidity() -> None:
    df = _make_ohlcv(220, start_price=100.0, drift=0.2)
    ta = compute_ta_snapshot(df, timeframe="4h")

    liquid = score_pair_snapshot(
        "BTC/USDT",
        timeframe="4h",
        ta=ta,
        ticker={"last_price": ta.close, "volume_24h_usdt": 500_000_000.0, "spread_pct": 0.01},
    )
    illiquid = score_pair_snapshot(
        "BTC/USDT",
        timeframe="4h",
        ta=ta,
        ticker={"last_price": ta.close, "volume_24h_usdt": 1_000_000.0, "spread_pct": 0.65},
    )
    assert illiquid.score < liquid.score
    assert "wide_spread" in illiquid.tags
    assert "low_liquidity" in illiquid.tags


def test_load_whitelist_pairs_reads_20_bybit_pairs() -> None:
    cfg = Path("/configs/dry_run/freqtrade.config.json")
    pairs = load_whitelist_pairs(cfg)
    assert len(pairs) == 20
    assert "BTC/USDT" in pairs
    assert all("/" in p and ":" not in p for p in pairs)


def test_scanner_run_requires_operator_auth_and_validates_timeframe() -> None:
    client = TestClient(app)
    resp = client.post("/api/v1/scanner/run")
    assert resp.status_code == 401

    bad_tf = client.get("/api/v1/scanner/latest?timeframe=7m")
    assert bad_tf.status_code == 400
