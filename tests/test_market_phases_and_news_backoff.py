from __future__ import annotations

import email.message
import urllib.error
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from tradeai_ai_worker import news_engine
from tradeai_ai_worker.market_scanner import score_pair_snapshot
from tradeai_ai_worker.ta_engine import (
    TASnapshot,
    _classify_market_phase,
    compute_market_phases_df,
    compute_ta_snapshot,
)


def _base_series(
    n: int = 120,
    *,
    start: float = 100.0,
    drift: float = 0.0,
    amp: float = 0.4,
    wick: float = 0.3,
    vol: float = 1000.0,
) -> pd.DataFrame:
    t0 = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    px = start
    for i in range(n):
        ts = t0 + timedelta(hours=4 * i)
        o = px
        c = max(1.0, o + drift + amp * np.sin(i / 2.5))
        h = max(o, c) + wick
        l = min(o, c) - wick
        rows.append({"date": ts, "open": o, "high": h, "low": l, "close": c, "volume": vol})
        px = c
    return pd.DataFrame(rows)


def test_market_phases_strictly_causal_and_match_snapshot() -> None:
    df = _base_series(140, start=100.0, drift=-0.25, amp=0.8)
    # Добавим отскок в середине и убедимся в совпадении
    for k in range(105, 112):
        prev_c = float(df.loc[k - 1, "close"])
        df.loc[k, "open"] = prev_c
        df.loc[k, "close"] = prev_c + 1.1
        df.loc[k, "high"] = prev_c + 1.4
        df.loc[k, "low"] = prev_c - 0.2

    full_df = compute_market_phases_df(df)
    cutoff = 112
    df_mut = df.copy()
    df_mut.loc[cutoff:, ["open", "high", "low", "close"]] *= 5.0
    df_mut.loc[cutoff:, "volume"] *= 20.0
    mut_df = compute_market_phases_df(df_mut)

    assert (full_df.loc[: cutoff - 1, "market_phase"] == mut_df.loc[: cutoff - 1, "market_phase"]).all()
    assert (full_df.loc[: cutoff - 1, "ta_trend_regime"] == mut_df.loc[: cutoff - 1, "ta_trend_regime"]).all()

    for idx in (40, 80, 108, 111):
        prefix = df.iloc[: idx + 1].copy()
        snap = compute_ta_snapshot(prefix, timeframe="4h")
        assert snap.market_phase == full_df.loc[idx, "market_phase"]
        assert snap.trend_regime == full_df.loc[idx, "ta_trend_regime"]


def test_synthetic_detection_of_market_phases() -> None:
    # 1. Capitulation (резкое падение + объём)
    df_cap = _base_series(80, start=120.0, drift=0.0, amp=0.2)
    c_prev = float(df_cap.loc[78, "close"])
    df_cap.loc[79, ["open", "high", "low", "close", "volume"]] = [c_prev, c_prev + 0.1, c_prev * 0.93, c_prev * 0.94, 5000.0]
    assert compute_ta_snapshot(df_cap, timeframe="4h").market_phase == "capitulation"

    # 2. Breakdown (обновление 20-барового минимума при обычном объёме и RSI > 28)
    df_brk_down = _base_series(80, start=100.0, drift=0.2, amp=1.5, wick=0.4)
    prior_min = float(df_brk_down["low"].iloc[-21:-1].min())
    df_brk_down.loc[79, ["open", "high", "low", "close", "volume"]] = [prior_min + 0.15, prior_min + 0.25, prior_min - 0.3, prior_min - 0.15, 1000.0]
    assert compute_ta_snapshot(df_brk_down, timeframe="4h").market_phase == "breakdown"

    # 3. Breakout up
    df_brk_up = _base_series(80, start=100.0, drift=0.2, amp=0.3)
    prior_max = float(df_brk_up["high"].iloc[-21:-1].max())
    df_brk_up.loc[79, ["open", "high", "low", "close", "volume"]] = [prior_max - 0.5, prior_max + 2.5, prior_max - 0.6, prior_max + 2.0, 2200.0]
    assert compute_ta_snapshot(df_brk_up, timeframe="4h").market_phase == "breakout_up"

    # 4. Support test (тест нижней поддержки с удержанием / тенью снизу в широком канале)
    df_sup = _base_series(80, start=100.0, drift=0.0, amp=2.0, wick=0.4)
    sup_lvl = float(df_sup["low"].iloc[-21:-1].min())
    df_sup.loc[79, ["open", "high", "low", "close", "volume"]] = [sup_lvl + 0.4, sup_lvl + 0.7, sup_lvl - 0.1, sup_lvl + 0.6, 1100.0]
    assert compute_ta_snapshot(df_sup, timeframe="4h").market_phase == "support_test"

    # 5. Resistance test (тест верхнего сопротивления без пробоя в широком канале)
    df_res = _base_series(80, start=100.0, drift=0.0, amp=2.0, wick=0.4)
    res_lvl = float(df_res["high"].iloc[-21:-1].max())
    df_res.loc[79, ["open", "high", "low", "close", "volume"]] = [res_lvl - 0.6, res_lvl - 0.05, res_lvl - 0.7, res_lvl - 0.2, 1100.0]
    assert compute_ta_snapshot(df_res, timeframe="4h").market_phase == "resistance_test"

    # 6. Squeeze (узкий Боллинджер и низкий ADX)
    df_sqz = _base_series(90, start=100.0, drift=0.0, amp=0.05, wick=0.15)
    assert compute_ta_snapshot(df_sqz, timeframe="4h").market_phase == "squeeze"

    # 7. Rebound (старший нисходящий тренд EMA20 < EMA50, но цена отскочила выше EMA9/EMA20 и MACD растёт)
    df_reb = _base_series(120, start=180.0, drift=-0.9, amp=0.2, wick=0.3)
    for k in range(115, 120):
        prev_c = float(df_reb.loc[k - 1, "close"])
        df_reb.loc[k, "open"] = prev_c
        df_reb.loc[k, "close"] = prev_c + 1.15
        df_reb.loc[k, "high"] = prev_c + 1.35
        df_reb.loc[k, "low"] = prev_c - 0.1
    assert compute_ta_snapshot(df_reb, timeframe="4h").market_phase == "rebound"

    # 8. Прямая проверка _classify_market_phase для pullback_in_uptrend, uptrend, downtrend, accumulation
    assert (
        _classify_market_phase(
            trend_regime="uptrend",
            open_px=105.0,
            high_px=106.0,
            low_px=104.2,
            close_px=105.6,
            ema_9=106.0,
            ema_20=104.8,
            ema_50=101.0,
            vwap_20=104.5,
            rsi_14=50.0,
            adx_14=28.0,
            bb_width_pct=11.0,
            bb_width_q20=9.0,
            prior_high_20=112.0,
            prior_low_20=98.0,
            ret_1=0.005,
            ret_3=0.01,
            volume_zscore=0.2,
            macd_turning_up=False,
        )
        == "pullback_in_uptrend"
    )
    assert (
        _classify_market_phase(
            trend_regime="uptrend",
            open_px=108.0,
            high_px=109.0,
            low_px=107.8,
            close_px=108.8,
            ema_9=107.5,
            ema_20=105.0,
            ema_50=101.0,
            vwap_20=106.0,
            rsi_14=66.0,
            adx_14=32.0,
            bb_width_pct=11.0,
            bb_width_q20=9.0,
            prior_high_20=114.0,
            prior_low_20=98.0,
            ret_1=0.007,
            ret_3=0.02,
            volume_zscore=0.5,
            macd_turning_up=True,
        )
        == "uptrend"
    )
    assert (
        _classify_market_phase(
            trend_regime="downtrend",
            open_px=95.0,
            high_px=95.2,
            low_px=94.0,
            close_px=94.2,
            ema_9=95.8,
            ema_20=97.0,
            ema_50=101.0,
            vwap_20=96.5,
            rsi_14=38.0,
            adx_14=35.0,
            bb_width_pct=12.0,
            bb_width_q20=9.0,
            prior_high_20=103.0,
            prior_low_20=90.0,
            ret_1=-0.008,
            ret_3=-0.02,
            volume_zscore=0.1,
            macd_turning_up=False,
        )
        == "downtrend"
    )
    assert (
        _classify_market_phase(
            trend_regime="sideways",
            open_px=100.0,
            high_px=100.8,
            low_px=99.2,
            close_px=100.2,
            ema_9=100.0,
            ema_20=100.1,
            ema_50=100.2,
            vwap_20=100.0,
            rsi_14=50.0,
            adx_14=15.0,
            bb_width_pct=11.0,
            bb_width_q20=8.0,
            prior_high_20=106.0,
            prior_low_20=94.0,
            ret_1=0.002,
            ret_3=0.005,
            volume_zscore=0.0,
            macd_turning_up=False,
        )
        == "accumulation"
    )
    # Регрессия узкого канала (~1.2% ширина): должен классифицироваться как squeeze, а не support_test/resistance_test
    assert (
        _classify_market_phase(
            trend_regime="sideways",
            open_px=100.2,
            high_px=100.5,
            low_px=100.0,
            close_px=100.4,
            ema_9=100.1,
            ema_20=100.1,
            ema_50=100.1,
            vwap_20=100.1,
            rsi_14=50.0,
            adx_14=15.0,
            bb_width_pct=3.5,
            bb_width_q20=4.0,
            prior_high_20=100.6,
            prior_low_20=99.4,
            ret_1=0.002,
            ret_3=0.004,
            volume_zscore=0.0,
            macd_turning_up=False,
        )
        == "squeeze"
    )


def test_scanner_scoring_uses_market_phase_and_preserves_legacy_breakdown() -> None:
    # 1. Legacy TASnapshot с market_phase='unknown' сохраняет прежний балл 38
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
    assert sum(p["points"] for p in legacy_res.score_breakdown or []) == legacy_res.score

    # 2. Фаза rebound смягчает штраф downtrend на +10 (итог -4 вместо -14)
    reb_ta = TASnapshot(
        close=100.0,
        candle_ts_utc=datetime(2026, 12, 7, 16, 0, tzinfo=timezone.utc),
        market_regime="downtrend",
        trend_regime="downtrend",
        market_phase="rebound",
        is_high_volatility=False,
        indicators={"rsi_14": 48.0, "volume_zscore": 0.2},
        levels={},
        signals={"macd_bullish": True, "above_vwap": True, "rebound": True},
    )
    reb_res = score_pair_snapshot("BTC/USDT", timeframe="4h", ta=reb_ta)
    assert reb_res.market_phase == "rebound"
    assert reb_res.score == 57.0  # 50 - 14 + 10 + 7 + 4
    assert reb_res.score_version == "market_phase_v3"
    assert "rebound" in reb_res.tags
    assert sum(p["points"] for p in reb_res.score_breakdown or []) == reb_res.score


def test_news_engine_429_backoff_and_polite_interval(monkeypatch) -> None:
    news_engine._RSS_LAST_ATTEMPT.clear()
    news_engine._RSS_COOLDOWN_UNTIL.clear()
    news_engine._RSS_429_STREAK.clear()

    calls: dict[str, int] = {}
    reported: list[tuple[str, str, int, str]] = []
    coindesk_fail = True

    def fake_stream(url, *, source, reliability, timeout=8.0, limit=20, use_proxy=False):
        calls[source] = calls.get(source, 0) + 1
        if source == "coindesk" and coindesk_fail:
            hdrs = email.message.Message()
            hdrs["Retry-After"] = "1200"
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", hdrs, None)
        return [], "ok", ""

    monkeypatch.setattr(news_engine, "read_rss_stream", fake_stream)
    monkeypatch.setenv("TELEGRAM_HTTPS_PROXY", "http://127.0.0.1:7890")

    t0 = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
    news_engine.fetch_rss_news(report=lambda s, st, c, e: reported.append((s, st, c, e)), now_utc=t0)
    # На 429 не должно быть повторного вызова через прокси в этом же цикле!
    assert calls["coindesk"] == 1
    assert ("coindesk", "error", 0, "HTTP429") in reported

    # Через 5 минут (меньше 1200s Retry-After) coindesk пропускается без HTTP-запроса
    t1 = t0 + timedelta(minutes=5)
    reported.clear()
    news_engine.fetch_rss_news(report=lambda s, st, c, e: reported.append((s, st, c, e)), now_utc=t1)
    assert calls["coindesk"] == 1
    assert all(src != "coindesk" for src, *_ in reported)

    # После очистки памяти persisted_health с HTTP429 (5 мин назад) тоже блокирует немедленный запрос
    news_engine._RSS_LAST_ATTEMPT.clear()
    news_engine._RSS_COOLDOWN_UNTIL.clear()
    news_engine._RSS_429_STREAK.clear()
    news_engine.fetch_rss_news(
        now_utc=t1,
        persisted_health={"coindesk": ("HTTP429", t0)},
    )
    assert calls["coindesk"] == 1

    # После окончания паузы и успешного ответа действует RSS_MIN_INTERVAL_SECS (900с)
    coindesk_fail = False
    t2 = t0 + timedelta(minutes=21)
    news_engine.fetch_rss_news(now_utc=t2)
    assert calls["coindesk"] == 2
    news_engine.fetch_rss_news(now_utc=t2 + timedelta(minutes=5))
    assert calls["coindesk"] == 2
    news_engine.fetch_rss_news(now_utc=t2 + timedelta(minutes=16))
    assert calls["coindesk"] == 3
