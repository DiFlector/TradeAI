from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from tradeai_ai_worker.market_scanner import score_pair_snapshot
from tradeai_ai_worker.post_drop_analyzer import (
    add_cross_market_post_drop_context,
    compute_post_drop_df,
)
from tradeai_ai_worker.ta_engine import TASnapshot, compute_ta_snapshot
from tradeai_shared.ai_analysis_service import build_analysis_messages


def _make_ohlcv(
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    volumes: list[float],
    start_ts: datetime | None = None,
) -> pd.DataFrame:
    t0 = start_ts or datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    for i, (o, h, l, c, v) in enumerate(zip(opens, highs, lows, closes, volumes)):
        rows.append(
            {
                "date": t0 + timedelta(hours=4 * i),
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": float(v),
            }
        )
    return pd.DataFrame(rows)


def _flat_prefix(n: int = 50, price: float = 100.0, vol: float = 1000.0) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
    opens, highs, lows, closes, vols = [], [], [], [], []
    for i in range(n):
        c = price + 0.3 * np.sin(i / 2.0)
        o = price + 0.3 * np.sin((i - 1) / 2.0)
        h = max(o, c) + 0.4
        l = min(o, c) - 0.4
        opens.append(o)
        highs.append(h)
        lows.append(l)
        closes.append(c)
        vols.append(vol)
    return opens, highs, lows, closes, vols


def _append_bar(
    series: tuple[list[float], list[float], list[float], list[float], list[float]],
    o: float,
    h: float,
    l: float,
    c: float,
    v: float,
) -> None:
    series[0].append(o)
    series[1].append(h)
    series[2].append(l)
    series[3].append(c)
    series[4].append(v)


def test_post_drop_strictly_causal() -> None:
    s = _flat_prefix(55, price=100.0)
    # Резкое падение до 82 и восстановление с базой higher low
    _append_bar(s, 100.0, 100.2, 92.0, 92.5, 2200.0)
    _append_bar(s, 92.5, 93.0, 82.0, 83.0, 3200.0)
    _append_bar(s, 83.0, 85.0, 82.6, 84.5, 2400.0)
    _append_bar(s, 84.5, 88.0, 84.0, 87.2, 2600.0)
    _append_bar(s, 87.2, 87.4, 84.2, 84.6, 1200.0)
    _append_bar(s, 84.6, 89.5, 84.4, 89.0, 2800.0)
    for k in range(15):
        base_c = 89.0 + 0.5 * k
        _append_bar(s, base_c, base_c + 1.0, base_c - 0.5, base_c + 0.6, 1500.0)

    df = _make_ohlcv(*s)
    full = compute_post_drop_df(df)

    cutoff = 62
    df_mut = df.copy()
    df_mut.loc[cutoff:, ["open", "high", "low", "close"]] *= 5.0
    df_mut.loc[cutoff:, "volume"] *= 20.0
    mut = compute_post_drop_df(df_mut)

    check_cols = (
        "in_post_drop_context",
        "post_drop_stage",
        "pd_drop_depth_pct",
        "pd_retrace_pct",
        "pd_bounce_vol_ratio",
        "pd_higher_low_formed",
        "pd_dist_to_overhead_pct",
        "pd_absorption_flag",
        "pd_range_contracting",
        "pd_bars_above_ema20_vwap",
    )
    for col in check_cols:
        a = full.loc[: cutoff - 1, col]
        b = mut.loc[: cutoff - 1, col]
        if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
            assert np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True), f"Drift in {col}"
        else:
            assert (a == b).all(), f"Drift in {col}"


def test_cross_market_post_drop_context_causal() -> None:
    s_btc = _flat_prefix(80, price=100.0)
    _append_bar(s_btc, 100.0, 100.2, 86.0, 86.5, 3500.0)
    for _ in range(19):
        _append_bar(s_btc, 86.5, 88.0, 86.0, 87.0, 1200.0)

    s_eth = _flat_prefix(80, price=50.0)
    _append_bar(s_eth, 50.0, 50.2, 43.0, 43.2, 3000.0)
    for _ in range(19):
        _append_bar(s_eth, 43.2, 46.5, 43.0, 46.2, 1400.0)

    s_sol = _flat_prefix(100, price=20.0)

    dfs = {
        "BTC/USDT": compute_post_drop_df(_make_ohlcv(*s_btc)),
        "ETH/USDT": compute_post_drop_df(_make_ohlcv(*s_eth)),
        "SOL/USDT": compute_post_drop_df(_make_ohlcv(*s_sol)),
    }
    add_cross_market_post_drop_context(dfs)

    cutoff = 85
    dfs_mut = {}
    for pair, orig in dfs.items():
        raw = orig[["date", "open", "high", "low", "close", "volume"]].copy()
        raw.loc[cutoff:, ["open", "high", "low", "close"]] *= 3.0
        raw.loc[cutoff:, "volume"] *= 10.0
        dfs_mut[pair] = compute_post_drop_df(raw)
    add_cross_market_post_drop_context(dfs_mut)

    for pair in dfs:
        for col in ("btc_post_drop_stage", "btc_above_ema20", "mkt_above_ema20_pct", "mkt_crash_selloff_pct"):
            a = dfs[pair].loc[: cutoff - 1, col]
            b = dfs_mut[pair].loc[: cutoff - 1, col]
            if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
                assert np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True)
            else:
                assert (a == b).all()


def test_synthetic_detection_of_all_7_post_drop_stages() -> None:
    # 1. Normal: спокойный флэт без падения >= 8%
    s_norm = _flat_prefix(70, price=100.0)
    out_norm = compute_post_drop_df(_make_ohlcv(*s_norm))
    assert out_norm["post_drop_stage"].iloc[-1] == "normal"

    # 2. Crash selloff: резкий обвал к новому дну с закрытием у минимума и малой нижней тенью
    s_crash = _flat_prefix(55, price=100.0)
    _append_bar(s_crash, 100.0, 100.2, 91.0, 91.5, 2500.0)
    _append_bar(s_crash, 91.5, 91.8, 82.0, 82.4, 4200.0)
    out_crash = compute_post_drop_df(_make_ohlcv(*s_crash))
    assert out_crash["post_drop_stage"].iloc[-1] == "crash_selloff"

    # 3. Drop resistance: удержание нижней зоны у дна после обвала (поглощение / небольшое удержание < 12% retrace)
    s_res = [list(x) for x in s_crash]
    _append_bar(tuple(s_res), 82.4, 84.0, 82.1, 83.2, 1400.0)
    out_res = compute_post_drop_df(_make_ohlcv(*tuple(s_res)))
    assert out_res["post_drop_stage"].iloc[-1] == "drop_resistance"

    # 4. Weak relief bounce: первый отскок >= 2% от дна и >= 12% коррекции волны, ниже EMA20, без базы higher low
    s_bounce = [list(x) for x in s_res]
    _append_bar(tuple(s_bounce), 83.2, 86.2, 83.0, 85.8, 1200.0)
    out_bounce = compute_post_drop_df(_make_ohlcv(*tuple(s_bounce)))
    assert out_bounce["post_drop_stage"].iloc[-1] == "weak_relief_bounce"

    # 5. Failed bounce risk: после отскока >= 15% резкий отбой вниз под EMA9/EMA20 с верхней тенью
    s_fail = [list(x) for x in s_bounce]
    _append_bar(tuple(s_fail), 85.8, 88.2, 83.4, 83.8, 1800.0)
    out_fail = compute_post_drop_df(_make_ohlcv(*tuple(s_fail)))
    assert out_fail["post_drop_stage"].iloc[-1] == "failed_bounce_risk"

    # 6. Base higher low: первый пик отскока -> откат выше drop_low * 1.005 -> отбой вверх, но ещё без >=2 баров над EMA20/VWAP20
    s_hl = [list(x) for x in s_crash]
    _append_bar(tuple(s_hl), 82.4, 86.5, 82.2, 85.6, 1800.0)  # первый пик отскока = 86.5 (>= 82 * 1.02)
    _append_bar(tuple(s_hl), 85.6, 85.8, 83.4, 84.0, 1100.0)  # откат к retest_low = 83.4 (> 82.41)
    _append_bar(tuple(s_hl), 84.0, 85.2, 83.6, 84.9, 1300.0)  # отбой от 83.4 (>= 83.4*1.008), закрытие ниже EMA20 -> base_higher_low
    _append_bar(tuple(s_hl), 84.9, 86.0, 84.2, 85.8, 1600.0)  # закрепление выше минимума базы (bars_since_low = 4)
    out_hl = compute_post_drop_df(_make_ohlcv(*tuple(s_hl)))
    assert bool(out_hl["pd_higher_low_formed"].iloc[-1]) is True
    assert out_hl["post_drop_stage"].iloc[-1] == "base_higher_low"

    # 7. Confirmed recovery: пробой и минимум 2 подряд закрытых свечи выше EMA20 и VWAP20 с retrace >= 35% и higher low
    s_rec = [list(x) for x in s_hl]
    _append_bar(tuple(s_rec), 85.8, 92.8, 85.6, 92.5, 2900.0)
    _append_bar(tuple(s_rec), 92.5, 95.0, 91.5, 94.5, 2800.0)
    _append_bar(tuple(s_rec), 94.5, 96.5, 93.8, 95.8, 2900.0)
    out_rec = compute_post_drop_df(_make_ohlcv(*tuple(s_rec)))
    assert int(out_rec["pd_bars_above_ema20_vwap"].iloc[-1]) >= 2
    assert float(out_rec["pd_retrace_pct"].iloc[-1]) >= 35.0
    assert out_rec["post_drop_stage"].iloc[-1] == "confirmed_recovery"


def test_ta_snapshot_exposes_post_drop_stage_and_causal_metrics() -> None:
    s = _flat_prefix(55, price=100.0)
    _append_bar(s, 100.0, 100.2, 91.0, 91.5, 2500.0)
    _append_bar(s, 91.5, 91.8, 82.0, 82.4, 4200.0)
    _append_bar(s, 82.4, 84.0, 82.1, 83.2, 1400.0)
    _append_bar(s, 83.2, 86.2, 83.0, 85.8, 1200.0)
    _append_bar(s, 85.8, 88.2, 83.4, 83.8, 1800.0)

    df = _make_ohlcv(*s)
    snap = compute_ta_snapshot(df, timeframe="4h")
    assert snap.post_drop_stage == "failed_bounce_risk"
    assert snap.indicators["pd_in_context"] == 1.0
    assert snap.indicators["pd_drop_depth_pct"] is not None and snap.indicators["pd_drop_depth_pct"] <= -10.0
    assert snap.levels["pd_overhead_resistance"] is not None
    assert snap.levels["pd_dist_to_overhead_pct"] is not None
    assert snap.signals["pd_failed_bounce_risk"] is True

    # Строгая каузальность: мутация будущих свечей после среза не меняет прежний TASnapshot
    df_ext = df.copy()
    last_ts = pd.to_datetime(df_ext["date"].iloc[-1], utc=True)
    extra = pd.DataFrame(
        [
            {"date": last_ts + timedelta(hours=4), "open": 500.0, "high": 600.0, "low": 400.0, "close": 550.0, "volume": 99999.0},
            {"date": last_ts + timedelta(hours=8), "open": 550.0, "high": 700.0, "low": 500.0, "close": 650.0, "volume": 99999.0},
        ]
    )
    snap_cut = compute_ta_snapshot(
        pd.concat([df_ext, extra], ignore_index=True),
        timeframe="4h",
        now_utc=last_ts.to_pydatetime() + timedelta(hours=4),
    )
    assert snap_cut.post_drop_stage == snap.post_drop_stage
    assert snap_cut.levels["pd_overhead_resistance"] == snap.levels["pd_overhead_resistance"]


def test_scanner_v4_scoring_uses_post_drop_and_preserves_legacy() -> None:
    # 1. Legacy TASnapshot с post_drop_stage='unknown' сохраняет прежний балл без post_drop_v4
    legacy_ta = TASnapshot(
        close=100.0,
        candle_ts_utc=datetime(2026, 12, 7, 16, 0, tzinfo=timezone.utc),
        market_regime="high_volatility",
        trend_regime="downtrend",
        is_high_volatility=True,
        indicators={"rsi_14": 26.38},
        levels={},
        signals={"oversold": True},
    )
    legacy_res = score_pair_snapshot("BTC/USDT", timeframe="4h", ta=legacy_ta)
    assert legacy_res.score == 38.0
    assert legacy_res.score_version == "trend_and_volatility_v2"

    # 2. post_drop_stage='failed_bounce_risk' и слабый отскок под потолком снижают рейтинг vs 'normal'
    base_kw = dict(
        close=100.0,
        candle_ts_utc=datetime(2026, 12, 7, 16, 0, tzinfo=timezone.utc),
        market_regime="downtrend",
        trend_regime="downtrend",
        market_phase="rebound",
        is_high_volatility=False,
        levels={"pd_dist_to_overhead_pct": 1.2},
        signals={"macd_bullish": True, "above_vwap": True},
    )
    res_norm = score_pair_snapshot(
        "XRP/USDT",
        timeframe="4h",
        ta=TASnapshot(post_drop_stage="normal", indicators={"rsi_14": 48.0, "pd_bounce_vol_ratio": 0.55}, **base_kw),
    )
    res_fail = score_pair_snapshot(
        "XRP/USDT",
        timeframe="4h",
        ta=TASnapshot(post_drop_stage="failed_bounce_risk", indicators={"rsi_14": 48.0, "pd_bounce_vol_ratio": 0.55}, **base_kw),
    )
    res_weak = score_pair_snapshot(
        "XRP/USDT",
        timeframe="4h",
        ta=TASnapshot(post_drop_stage="weak_relief_bounce", indicators={"rsi_14": 48.0, "pd_bounce_vol_ratio": 0.55}, **base_kw),
    )
    assert res_norm.score_version == "post_drop_v4"
    assert res_fail.score_version == "post_drop_v4"
    assert res_fail.score == res_norm.score - 10.0
    assert res_weak.score == res_norm.score - 6.0
    assert "pd_failed_bounce" in res_fail.tags
    assert "pd_weak_bounce" in res_weak.tags
    assert sum(p["points"] for p in res_fail.score_breakdown or []) == res_fail.score


def test_build_analysis_messages_includes_post_drop_diagnostics() -> None:
    msgs = build_analysis_messages(
        symbol="BTC/USDT",
        timeframe="4h",
        market_snapshot={
            "price": 44140.0,
            "score": 41.0,
            "market_regime": "high_volatility",
            "trend_regime": "downtrend",
            "market_phase": "rebound",
            "post_drop_stage": "weak_relief_bounce",
            "indicators": {
                "pd_in_context": 1.0,
                "pd_drop_depth_pct": -33.59,
                "pd_retrace_pct": 15.9,
                "pd_bounce_vol_ratio": 0.44,
                "pd_higher_low": 0.0,
                "pd_bars_above_ema20_vwap": 0.0,
                "btc_above_ema20": 0.0,
                "mkt_above_ema20_pct": 15.0,
            },
            "levels": {
                "pd_overhead_resistance": 48630.0,
                "pd_dist_to_overhead_pct": 1.8,
            },
        },
        news_items=[],
    )
    user_text = msgs[1].content
    assert '"post_drop_stage": "weak_relief_bounce"' in user_text
    assert '"post_drop_diagnostics":' in user_text
    assert '"bounce_vol_ratio": 0.44' in user_text
    assert '"dist_to_overhead_pct": 1.8' in user_text
    assert '"btc_above_ema20": false' in user_text
