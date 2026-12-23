"""Строго каузальное исследование пост-обвальных и восстановительных стратегий ниже BTC 1D EMA200 (П.2).

Переиспользует ядро `hypothesis_core.py`, `goal_v3_studies.py`, `post_drop_analyzer.py`
и `post_drop_v4_backtest.py`, не модифицируя неизменяемый датасет `bybit_micro_v2/`.
"""
from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from tradeai_ai_worker.goal_v3_studies import augment_dfs_for_goal_v3, compute_confluence_bar_score
from tradeai_ai_worker.hypothesis_core import (
    BYBIT_20_RULES_2026_12_06,
    CRASH_END,
    CRASH_START,
    DEV_END,
    DEV_START,
    OOS2026_END,
    OOS2026_START,
    PAIRS_20,
    SUB_WINDOWS,
    SimTrade,
    StrategyConfig,
    _side_cost,
    _to_utc_ns,
    add_cross_sweep_breadth,
    attach_btc_1d_and_fng,
    compute_pair_4h_indicators,
    compute_window_metrics,
    load_fear_and_greed_df,
    load_ohlcv_feather,
    prepare_simulation_bars,
)
from tradeai_ai_worker.market_phases_study import _b0_filter, _compute_buy_and_hold_benchmarks
from tradeai_ai_worker.micro_spot_simulator import round_down_decimal
from tradeai_ai_worker.post_drop_v4_backtest import enrich_for_v4_backtest
from tradeai_ai_worker.hypothesis_core import simulate_dual_regime

FORWARD_START = pd.Timestamp("2026-12-06 00:00:00+00:00")
DEV_HALVES: tuple[str, ...] = ("2023_H2", "2024_H1", "2024_H2", "2025_H1", "2025_H2")


@dataclass(frozen=True)
class HypothesisSpec:
    key: str
    title: str
    description: str
    sl_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    time_stop_h: float = 96.0


HYPOTHESIS_SPECS: tuple[HypothesisSpec, ...] = (
    HypothesisSpec(
        key="R1_v3_recovery_all",
        title="R1: Переход в confirmed_recovery (все режимы BTC)",
        description="Первый бар confirmed_recovery + bvol>=1.0 + ovh>2.5% + BTC>EMA20 + mkt>=40% + ~shock + >=5M (SL 1.5x / TP 3.0x / 96h).",
        sl_atr_mult=1.5, tp_atr_mult=3.0, time_stop_h=96.0,
    ),
    HypothesisSpec(
        key="R2_v3_recovery_bear_only",
        title="R2: Переход в confirmed_recovery строго ниже BTC 1D EMA200",
        description="То же R1, но строго при btc_1d_bull_200 == 0.0 (SL 1.5x / TP 3.0x / 96h).",
        sl_atr_mult=1.5, tp_atr_mult=3.0, time_stop_h=96.0,
    ),
    HypothesisSpec(
        key="R3_v3_recovery_tight_exit_bear",
        title="R3: Переход в confirmed_recovery ниже EMA200 (укороченный выход)",
        description="То же R2 с более быстрым выходом для медвежьих отскоков (SL 1.5x / TP 2.5x / 60h).",
        sl_atr_mult=1.5, tp_atr_mult=2.5, time_stop_h=60.0,
    ),
    HypothesisSpec(
        key="R4_recovery_hl_volratio_bear",
        title="R4: Первый бар confirmed_recovery с базой HL и vol_ratio >= 1.15",
        description="Медвежий 1D BTC, база Higher Low, ovh>2.5%, vol_ratio>=1.15, mkt>=50%, bb_z<=2.2, >=5M (SL 1.5x / TP 3.0x / 96h).",
        sl_atr_mult=1.5, tp_atr_mult=3.0, time_stop_h=96.0,
    ),
    HypothesisSpec(
        key="R5_recovery_pullback_retest_bear",
        title="R5: Откат к EMA20/VWAP20 внутри confirmed_recovery (ниже EMA200)",
        description="Ретест max(EMA20,VWAP20)*1.005 с зелёным закрытием выше обоих, базой HL, ovh>2.5%, mkt>=40%, cooldown 24ч (SL 1.5x / TP 2.5x / 72h).",
        sl_atr_mult=1.5, tp_atr_mult=2.5, time_stop_h=72.0,
    ),
    HypothesisSpec(
        key="R6_bear_breadth_thrust_leaders",
        title="R6: Импульс широты (>=55%) на лидерах >=10M (ниже EMA200)",
        description="Свежий рывок mkt_above_ema20_pct >= 55% (в пределах 3 баров), BTC>EMA20, close>EMA20/VWAP20, RSI 45..68, рост MACD hist, >=10M (SL 1.5x / TP 2.5x / 72h).",
        sl_atr_mult=1.5, tp_atr_mult=2.5, time_stop_h=72.0,
    ),
    HypothesisSpec(
        key="R7_bear_donch20_reclaim",
        title="R7: 20-свечной пробой восстановления/нормы ниже EMA200",
        description="close > prev_high_20, vol_ratio>=1.25, стадия confirmed_recovery|normal, ovh>2%, mkt>=50%, bb_z<=2.4, >=5M (SL 1.5x / TP 3.0x / 72h).",
        sl_atr_mult=1.5, tp_atr_mult=3.0, time_stop_h=72.0,
    ),
)

HYPOTHESIS_BY_KEY: dict[str, HypothesisSpec] = {h.key: h for h in HYPOTHESIS_SPECS}


def _fetch_bybit_closed_klines(
    symbol: str,
    interval: str,
    start_ms: int,
    closed_before_ms: int,
) -> list[dict[str, Any]]:
    """Загружает публичные свечи Bybit Spot V5, отбрасывая незакрытую текущую свечу."""
    sym = symbol.replace("/", "")
    cursor_end = closed_before_ms - 1
    rows_by_ts: dict[int, dict[str, Any]] = {}
    while cursor_end >= start_ms:
        url = (
            f"https://api.bybit.com/v5/market/kline?category=spot&symbol={sym}"
            f"&interval={interval}&start={start_ms}&end={cursor_end}&limit=1000"
        )
        with urllib.request.urlopen(url, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        ret_code = payload.get("retCode")
        if ret_code is None or int(ret_code) != 0:
            raise RuntimeError(f"Bybit kline error for {symbol} ({interval}): {payload.get('retMsg')}")
        raw_list = (payload.get("result") or {}).get("list") or []
        if not raw_list:
            break
        min_seen = cursor_end + 1
        for item in raw_list:
            ts_ms = int(item[0])
            if ts_ms < start_ms or ts_ms >= closed_before_ms:
                continue
            min_seen = min(min_seen, ts_ms)
            rows_by_ts[ts_ms] = {
                "date": datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "open": float(item[1]),
                "high": float(item[2]),
                "low": float(item[3]),
                "close": float(item[4]),
                "volume": float(item[5]),
            }
        if len(raw_list) < 1000 or min_seen <= start_ms or min_seen > cursor_end:
            break
        cursor_end = min_seen - 1
    return [rows_by_ts[k] for k in sorted(rows_by_ts)]


def fetch_forward_bybit_tail(
    pairs: Sequence[str] = PAIRS_20,
    *,
    start_utc: str = "2026-12-06T00:00:00Z",
    out_path: Path | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Загружает закрытый 4h/1d хвост Bybit Spot в отдельный JSON (не трогая bybit_micro_v2/)."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    cutoff_4h = pd.Timestamp(now).floor("4h")
    cutoff_1d = pd.Timestamp(now).floor("1d")
    start_4h_ms = int(pd.Timestamp(start_utc).timestamp() * 1000)
    # Для 1d берём с 2026-12-05 для бесшовной склейки по последнему закрытому дню
    start_1d_ms = int(pd.Timestamp("2026-12-05T00:00:00Z").timestamp() * 1000)

    pairs_4h: dict[str, list[dict[str, Any]]] = {}
    for pair in pairs:
        pairs_4h[pair] = _fetch_bybit_closed_klines(
            pair, "240", start_4h_ms, int(cutoff_4h.timestamp() * 1000)
        )
    btc_1d = _fetch_bybit_closed_klines(
        "BTC/USDT", "D", start_1d_ms, int(cutoff_1d.timestamp() * 1000)
    )

    payload = {
        "generated_at_utc": now.isoformat(),
        "start_4h_utc": start_utc,
        "cutoff_4h_close_utc": cutoff_4h.isoformat(),
        "cutoff_1d_close_utc": cutoff_1d.isoformat(),
        "pairs_4h": pairs_4h,
        "btc_1d": btc_1d,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _extend_fng_causally(fng_df: pd.DataFrame, max_4h_date: pd.Timestamp) -> pd.DataFrame:
    """Дотягивает F&G ffill-ом до конца forward-окна, не изменяя прошлые строки."""
    target_last_day = max_4h_date.floor("D")
    cur_max = fng_df["date"].max()
    if target_last_day <= cur_max:
        return fng_df
    extra_days = pd.date_range(cur_max + pd.Timedelta(days=1), target_last_day, freq="1D", tz="UTC", unit="ns")
    if len(extra_days) == 0:
        return fng_df
    base_sub = fng_df[["date", "value"]].copy()
    ext = pd.DataFrame({"date": _to_utc_ns(pd.Series(extra_days)), "value": float(base_sub["value"].iloc[-1])})
    comb = pd.concat([base_sub, ext], ignore_index=True).sort_values("date").reset_index(drop=True)
    comb["fng_value"] = comb["value"]
    comb["fng_ma3"] = comb["fng_value"].rolling(3, min_periods=1).mean()
    comb["fng_ma7"] = comb["fng_value"].rolling(7, min_periods=1).mean()
    comb["fng_prev1"] = comb["fng_value"].shift(1)
    comb["fng_delta_1d"] = comb["fng_value"] - comb["fng_prev1"]
    comb["fng_delta_3d"] = comb["fng_value"] - comb["fng_value"].shift(3)
    comb["fng_delta_7d"] = comb["fng_value"] - comb["fng_value"].shift(7)
    comb["avail_date_1d"] = _to_utc_ns(comb["date"] + pd.Timedelta(days=1))
    comb["avail_date_1h"] = _to_utc_ns(comb["date"] + pd.Timedelta(hours=1))
    return comb


def compute_bear_recovery_pair_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет строго каузальные одно-парные признаки для R1..R7."""
    out = df.copy()
    c = pd.to_numeric(out["close"], errors="coerce").astype(float)
    h = pd.to_numeric(out["high"], errors="coerce").astype(float)
    macd_line = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_sig
    out["macd_hist"] = macd_hist
    out["macd_hist_rising"] = ((macd_hist > 0.0) & (macd_hist > macd_hist.shift(1))).fillna(False).astype(bool)
    out["prev_high_20"] = h.shift(1).rolling(20, min_periods=20).max()
    return out


def add_bear_recovery_cross_features(dfs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Добавляет синхронные по дате признаки широты рынка и булевы маски R1..R7."""
    if not dfs:
        return dfs

    # Единая временная ось по рынку, чтобы не зависеть от случайных дыр в отдельной паре
    pct_frames = []
    for pair, df in dfs.items():
        idx_df = df.set_index("date")
        pct_frames.append(pd.to_numeric(idx_df["mkt_above_ema20_pct"], errors="coerce").rename(pair))
    mkt_series = pd.concat(pct_frames, axis=1).mean(axis=1).sort_index()
    prev_mkt = mkt_series.shift(1)
    cross_now = ((mkt_series >= 55.0) & (prev_mkt < 55.0)).fillna(False)
    cross_recent = (
        cross_now
        | cross_now.shift(1, fill_value=False)
        | cross_now.shift(2, fill_value=False)
    ).astype(bool)

    enriched: dict[str, pd.DataFrame] = {}
    for pair, raw_df in dfs.items():
        d = compute_bear_recovery_pair_features(raw_df)
        d["prev_mkt_above_ema20_pct"] = d["date"].map(prev_mkt).astype(float)
        d["mkt_breadth_cross_55_recent"] = d["date"].map(cross_recent).fillna(False).astype(bool)
        masks = compute_bear_recovery_masks(d)
        for col in masks.columns:
            d[col] = masks[col]
        enriched[pair] = d
    return enriched


def compute_bear_recovery_masks(df: pd.DataFrame) -> pd.DataFrame:
    """Вычисляет строго каузальные булевы сигналы R1..R7."""
    c = pd.to_numeric(df["close"], errors="coerce").astype(float)
    o = pd.to_numeric(df["open"], errors="coerce").astype(float)
    l = pd.to_numeric(df["low"], errors="coerce").astype(float)
    atr_pct = pd.to_numeric(df["atr_pct"], errors="coerce").astype(float)
    bull_1d = pd.to_numeric(df["btc_1d_bull_200"], errors="coerce")

    base_ok = df["valid_4h"].astype(bool) & (atr_pct > 0.0) & bull_1d.notna()
    bear_only = bull_1d == 0.0
    shock = df["shock_any_24h"].astype(bool)
    btc_above = df["btc_above_ema20"].astype(bool)
    mkt_above = pd.to_numeric(df["mkt_above_ema20_pct"], errors="coerce").astype(float)
    in_pd = df["in_post_drop_context"].astype(bool)
    pd_stage = df["post_drop_stage"].astype(str)
    prev_pd_stage = df["prev_post_drop_stage"].astype(str)
    ovh = pd.to_numeric(df["pd_dist_to_overhead_pct"], errors="coerce").astype(float)
    bvol = pd.to_numeric(df["pd_bounce_vol_ratio"], errors="coerce").astype(float)
    hl_formed = df["pd_higher_low_formed"].astype(bool)
    turnover = pd.to_numeric(df["turnover_24h"], errors="coerce").astype(float)
    vol_ratio = pd.to_numeric(df["vol_ratio"], errors="coerce").astype(float)
    bb_z = pd.to_numeric(df["bb_z"], errors="coerce").astype(float)
    rsi14 = pd.to_numeric(df["rsi14"], errors="coerce").astype(float)
    ema20_pd = pd.to_numeric(df["pd_ema_20"], errors="coerce").astype(float)
    vwap20_pd = pd.to_numeric(df["pd_vwap_20"], errors="coerce").astype(float)
    prev_high_20 = pd.to_numeric(df["prev_high_20"], errors="coerce").astype(float)

    r1 = (
        base_ok
        & (pd_stage == "confirmed_recovery")
        & (prev_pd_stage != "confirmed_recovery")
        & (bvol >= 1.0)
        & (ovh > 2.5)
        & btc_above
        & (mkt_above >= 40.0)
        & (~shock)
        & (turnover >= 5_000_000.0)
    ).fillna(False)

    r2 = (r1 & bear_only).fillna(False)
    r3 = r2.copy()

    r4 = (
        base_ok
        & bear_only
        & (pd_stage == "confirmed_recovery")
        & (prev_pd_stage != "confirmed_recovery")
        & hl_formed
        & (ovh > 2.5)
        & (vol_ratio >= 1.15)
        & btc_above
        & (mkt_above >= 50.0)
        & (~shock)
        & (turnover >= 5_000_000.0)
        & (bb_z <= 2.2)
    ).fillna(False)

    raw_r5 = (
        base_ok
        & bear_only
        & (pd_stage == "confirmed_recovery")
        & hl_formed
        & (l <= np.maximum(ema20_pd, vwap20_pd) * 1.005)
        & (c > ema20_pd)
        & (c > vwap20_pd)
        & (c > o)
        & (ovh > 2.5)
        & btc_above
        & (mkt_above >= 40.0)
        & (~shock)
        & (turnover >= 5_000_000.0)
    ).fillna(False).to_numpy(dtype=bool)

    # Строго каузальный cooldown: не чаще 1 сигнала на пару в 6 баров (24 часа)
    r5 = np.zeros(len(df), dtype=bool)
    dates_arr = pd.to_datetime(df["date"], utc=True).to_numpy()
    last_r5_ts: pd.Timestamp | None = None
    cooldown_td = np.timedelta64(24, "h")
    for idx in range(len(df)):
        if raw_r5[idx]:
            cur_ts = dates_arr[idx]
            if last_r5_ts is None or (cur_ts - last_r5_ts) >= cooldown_td:
                r5[idx] = True
                last_r5_ts = cur_ts

    r6 = (
        base_ok
        & bear_only
        & (mkt_above >= 55.0)
        & df["mkt_breadth_cross_55_recent"].astype(bool)
        & btc_above
        & (c > ema20_pd)
        & (c > vwap20_pd)
        & (c > o)
        & ((~in_pd) | (ovh > 2.5))
        & (~shock)
        & (turnover >= 10_000_000.0)
        & rsi14.between(45.0, 68.0)
        & df["macd_hist_rising"].astype(bool)
    ).fillna(False)

    r7 = (
        base_ok
        & bear_only
        & (c > prev_high_20)
        & (vol_ratio >= 1.25)
        & pd_stage.isin(["confirmed_recovery", "normal"])
        & ((~in_pd) | (ovh > 2.0))
        & btc_above
        & (mkt_above >= 50.0)
        & (~shock)
        & (turnover >= 5_000_000.0)
        & (bb_z <= 2.4)
    ).fillna(False)

    return pd.DataFrame(
        {
            "R1_v3_recovery_all": r1.astype(bool),
            "R2_v3_recovery_bear_only": r2.astype(bool),
            "R3_v3_recovery_tight_exit_bear": r3.astype(bool),
            "R4_recovery_hl_volratio_bear": r4.astype(bool),
            "R5_recovery_pullback_retest_bear": r5,
            "R6_bear_breadth_thrust_leaders": r6.astype(bool),
            "R7_bear_donch20_reclaim": r7.astype(bool),
        },
        index=df.index,
    )


def build_enriched_bundle(
    raw_4h: dict[str, pd.DataFrame],
    raw_btc_1d: pd.DataFrame,
    fng_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Полный строго каузальный пайплайн подготовки данных для бэктеста и аудита."""
    dfs_4h: dict[str, pd.DataFrame] = {}
    for pair, raw in raw_4h.items():
        ind = compute_pair_4h_indicators(raw, pair)
        dfs_4h[pair] = attach_btc_1d_and_fng(ind, raw_btc_1d, fng_df, fng_avail_col="avail_date_1d")
    add_cross_sweep_breadth(dfs_4h)
    dfs_aug = augment_dfs_for_goal_v3(dfs_4h)
    dfs_v4 = enrich_for_v4_backtest(dfs_aug)
    return add_bear_recovery_cross_features(dfs_v4)


def load_bundle_with_forward_tail(
    data_dir: Path,
    fng_path: Path,
    tail_json: dict[str, Any] | Path | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.Timestamp, dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Загружает bybit_micro_v2 и в памяти склеивает с закрытым хвостом 06.12..10.12."""
    tail: dict[str, Any] | None
    if isinstance(tail_json, Path):
        tail = json.loads(tail_json.read_text(encoding="utf-8")) if tail_json.is_file() else None
    else:
        tail = tail_json

    raw_btc_1d = load_ohlcv_feather(data_dir, "BTC/USDT", "1d")
    if tail and tail.get("btc_1d"):
        t1d = pd.DataFrame(tail["btc_1d"])
        t1d["date"] = _to_utc_ns(t1d["date"])
        raw_btc_1d = (
            pd.concat([raw_btc_1d, t1d], ignore_index=True)
            .sort_values("date")
            .drop_duplicates("date", keep="last")
            .reset_index(drop=True)
        )

    raw_4h: dict[str, pd.DataFrame] = {}
    max_4h_dates: list[pd.Timestamp] = []
    for pair in PAIRS_20:
        df = load_ohlcv_feather(data_dir, pair, "4h")
        tail_rows = (tail or {}).get("pairs_4h", {}).get(pair) or []
        if tail_rows:
            t4 = pd.DataFrame(tail_rows)
            t4["date"] = _to_utc_ns(t4["date"])
            df = (
                pd.concat([df, t4], ignore_index=True)
                .sort_values("date")
                .drop_duplicates("date", keep="last")
                .reset_index(drop=True)
            )
        raw_4h[pair] = df
        max_4h_dates.append(df["date"].max())

    max_4h_date = min(max_4h_dates) if max_4h_dates else CRASH_END
    fng_df = _extend_fng_causally(load_fear_and_greed_df(fng_path), max_4h_date)
    return build_enriched_bundle(raw_4h, raw_btc_1d, fng_df), max_4h_date, raw_4h, raw_btc_1d, fng_df


def audit_bear_recovery_causality(
    raw_4h: dict[str, pd.DataFrame],
    raw_btc_1d: pd.DataFrame,
    fng_df: pd.DataFrame,
    *,
    cutoffs: Sequence[pd.Timestamp] | None = None,
) -> dict[str, Any]:
    """Проверяет prefix-invariance всех признаков и масок R1..R7 по 20 парам на 4 срезах."""
    if cutoffs is None:
        cutoffs = (
            pd.Timestamp("2024-06-01 00:00:00+00:00"),
            pd.Timestamp("2025-06-01 00:00:00+00:00"),
            pd.Timestamp("2026-06-01 00:00:00+00:00"),
            pd.Timestamp("2026-12-01 00:00:00+00:00"),
        )
    full_bundle = build_enriched_bundle(raw_4h, raw_btc_1d, fng_df)
    check_cols = (
        "macd_hist",
        "macd_hist_rising",
        "prev_high_20",
        "prev_mkt_above_ema20_pct",
        "mkt_breadth_cross_55_recent",
        *(h.key for h in HYPOTHESIS_SPECS),
    )

    total_diffs = 0
    per_col_diffs: dict[str, int] = {c: 0 for c in check_cols}
    rows_checked = 0

    for cut in cutoffs:
        sub_4h = {p: df[df["date"] <= cut].reset_index(drop=True) for p, df in raw_4h.items()}
        sub_1d = raw_btc_1d[raw_btc_1d["date"] <= cut].reset_index(drop=True)
        sub_bundle = build_enriched_bundle(sub_4h, sub_1d, fng_df)
        for pair in raw_4h:
            a_df = sub_bundle[pair].reset_index(drop=True)
            b_df = full_bundle[pair][full_bundle[pair]["date"] <= cut].reset_index(drop=True)
            rows_checked += len(a_df)
            if len(a_df) != len(b_df):
                total_diffs += abs(len(a_df) - len(b_df)) + 1
                continue
            for col in check_cols:
                a_s = a_df[col]
                b_s = b_df[col]
                if pd.api.types.is_bool_dtype(a_s):
                    diffs = int((a_s.to_numpy(dtype=bool) != b_s.to_numpy(dtype=bool)).sum())
                else:
                    eq = np.isclose(a_s.to_numpy(dtype=float), b_s.to_numpy(dtype=float), rtol=1e-12, atol=1e-12, equal_nan=True)
                    diffs = int((~eq).sum())
                per_col_diffs[col] += diffs
                total_diffs += diffs

    return {
        "cutoffs": [c.isoformat() for c in cutoffs],
        "pairs_checked": len(raw_4h),
        "rows_checked": rows_checked,
        "total_diffs": total_diffs,
        "per_col_diffs": per_col_diffs,
        "passed": total_diffs == 0,
    }


def _compute_forward_window_metrics(
    trades: Sequence[SimTrade],
    daily_eq: pd.Series,
    end_ts: pd.Timestamp,
) -> dict[str, Any]:
    """Честно считает метрики короткого окна 06.12..end_ts от equity на момент конца 05.12."""
    eq_before = daily_eq[daily_eq.index < FORWARD_START]
    eq_fwd = daily_eq[(daily_eq.index >= FORWARD_START) & (daily_eq.index <= end_ts)]
    base_eq = float(eq_before.iloc[-1]) if not eq_before.empty else (float(eq_fwd.iloc[0]) if not eq_fwd.empty else 0.0)
    end_eq = float(eq_fwd.iloc[-1]) if not eq_fwd.empty else base_eq
    tr = [t for t in trades if FORWARD_START <= t.signal_time <= end_ts or FORWARD_START <= t.exit_time <= end_ts]
    wins = [t.net_pnl for t in tr if t.net_pnl > 0]
    losses = [abs(t.net_pnl) for t in tr if t.net_pnl <= 0]
    pf = (sum(wins) / sum(losses)) if sum(losses) > 0 else (99.0 if wins else 0.0)
    ret_pct = ((end_eq / base_eq) - 1.0) * 100.0 if base_eq > 0 else 0.0
    curve = pd.concat([pd.Series([base_eq]), eq_fwd]) if base_eq > 0 and not eq_fwd.empty else eq_fwd
    max_dd = abs(float(((curve / curve.cummax()) - 1.0).min() * 100.0)) if len(curve) > 1 else 0.0
    return {
        "trades": len(tr),
        "start_eq_usdt": round(base_eq, 2),
        "end_eq_usdt": round(end_eq, 2),
        "net_profit_usdt": round(end_eq - base_eq, 2),
        "ret_pct": round(float(ret_pct), 2),
        "max_dd_pct": round(float(max_dd), 2),
        "pf": round(float(pf), 2),
        "win_rate_pct": round((len(wins) / len(tr)) * 100.0, 1) if tr else 0.0,
        "trade_list": [
            {
                "pair": t.pair,
                "sleeve": t.sleeve,
                "signal_time": t.signal_time.isoformat(),
                "entry_time": t.entry_time.isoformat(),
                "exit_time": t.exit_time.isoformat(),
                "net_pnl": round(t.net_pnl, 4),
                "net_ret_pct": round(t.net_ret * 100.0, 2),
                "exit_reason": t.exit_reason,
            }
            for t in tr
        ],
    }


def simulate_bear_recovery(
    dfs_enriched: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    precomputed_bars: Any,
    *,
    hyp_key: str | None,
    mode: str,  # "standalone" | "plus_b1" | "b1_only"
    initial_wallet: float,
    stake_amount: float,
    max_open_trades: int,
    max_slots_per_sleeve: int,
    cost_mode: str,
    end_ts: pd.Timestamp,
) -> tuple[list[SimTrade], pd.Series, dict[str, Any]]:
    """Каузальный симулятор гипотез R1..R7 (standalone или совместно с B1_baseline_confluence_4)."""
    pair_list = list(dfs_enriched.keys())
    raw_timeline, bars = precomputed_bars
    timeline = [t for t in raw_timeline if DEV_START <= t <= end_ts]
    spec = HYPOTHESIS_BY_KEY[hyp_key] if hyp_key else None

    cash = float(initial_wallet)
    open_pos: dict[str, dict[str, Any]] = {}
    trades: list[SimTrade] = []
    eq_points: list[tuple[pd.Timestamp, float]] = []
    total_fees = 0.0
    blocked_stop = 0
    dummy_cfg = StrategyConfig(initial_wallet=initial_wallet, stake_amount=stake_amount, cost_mode=cost_mode)

    for ts in timeline:
        to_close: list[str] = []
        for pair, pos in open_pos.items():
            row = bars[pair].get(ts)
            if row is None or ts < pos["entry_time"]:
                continue
            bo, bh, bl, bc = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
            age_h = (ts + pd.Timedelta(hours=4) - pos["entry_time"]).total_seconds() / 3600.0
            exit_px: float | None = None
            reason = ""
            if bo <= pos["sl_price"]:
                exit_px, reason = bo, "sl_gap"
            elif bo >= pos["tp_price"]:
                exit_px, reason = bo, "tp_gap"
            elif bl <= pos["sl_price"]:
                exit_px, reason = pos["sl_price"], "sl"
            elif bh >= pos["tp_price"]:
                exit_px, reason = pos["tp_price"], "tp"
            elif age_h >= pos["time_stop_h"]:
                exit_px, reason = bc, "time_stop"

            if exit_px is not None:
                cs = _side_cost(pair, float(row.get("turnover_24h") or pos["entry_turnover"]), dummy_cfg, pair_spreads)
                gross = pos["qty"] * exit_px
                exit_fee = gross * cs
                net_proceeds = gross - exit_fee
                total_fees += exit_fee
                net_pnl = net_proceeds - pos["gross_spent"]
                cash += net_proceeds
                trades.append(
                    SimTrade(
                        pair=pair,
                        sleeve=pos["sleeve"],
                        signal_time=pos["signal_time"],
                        entry_time=pos["entry_time"],
                        exit_time=ts + pd.Timedelta(hours=4) if reason == "time_stop" else ts,
                        entry_price=pos["entry_price"],
                        exit_price=float(exit_px),
                        stake_usdt=pos["gross_spent"],
                        qty=pos["qty"],
                        net_pnl=float(net_pnl),
                        net_ret=float(net_pnl / pos["gross_spent"]),
                        fee_paid_usdt=float(pos["entry_fee"] + exit_fee),
                        exit_reason=reason,
                        hold_hours=float(age_h),
                        features=pos["features"],
                    )
                )
                to_close.append(pair)
        for p in to_close:
            del open_pos[p]

        if len(open_pos) < max_open_trades and ts + pd.Timedelta(hours=4) <= end_ts:
            sleeve_counts: dict[str, int] = {}
            for pos in open_pos.values():
                sleeve_counts[pos["sleeve"]] = sleeve_counts.get(pos["sleeve"], 0) + 1

            candidates: list[tuple[int, str, dict[str, Any], str]] = []
            for pair in pair_list:
                if pair in open_pos:
                    continue
                row = bars[pair].get(ts)
                if row is None or not math.isfinite(row.get("next_open", np.nan)):
                    continue
                atr_pct = float(row.get("atr_pct") or 0.0)
                if not math.isfinite(atr_pct) or atr_pct <= 0.0:
                    continue
                turnover_now = float(row.get("turnover_24h") or 0.0)
                shock = bool(row.get("shock_any_24h"))

                added_b1 = False
                if mode in ("plus_b1", "b1_only"):
                    sc, tag, anchor = compute_confluence_bar_score(row)
                    liq_ok = turnover_now >= (5_000_000.0 if tag == "donchian_4h" else 2_000_000.0)
                    s4_ok = (not shock) or (
                        tag != "donchian_4h"
                        and int(row.get("sweep_breadth") or 0) >= int(row.get("eff_breadth_req") or 99) + 1
                    )
                    if anchor and liq_ok and s4_ok and sc >= 4:
                        candidates.append((sc, pair, row, tag))
                        added_b1 = True

                if (not added_b1) and spec is not None and mode in ("standalone", "plus_b1"):
                    if bool(row.get(spec.key)):
                        if sleeve_counts.get(spec.key, 0) < max_slots_per_sleeve:
                            candidates.append((1, pair, row, spec.key))

            candidates.sort(key=lambda x: (-x[0], x[1]))
            for sc, pair, row, sleeve_tag in candidates:
                if len(open_pos) >= max_open_trades:
                    break
                if spec is not None and sleeve_tag == spec.key and sleeve_counts.get(sleeve_tag, 0) >= max_slots_per_sleeve:
                    continue
                if stake_amount > cash:
                    continue
                entry_px = float(row["next_open"])
                atr_pct = float(row["atr_pct"])
                turnover_now = float(row.get("turnover_24h") or 0.0)
                cs = _side_cost(pair, turnover_now, dummy_cfg, pair_spreads)
                rules = BYBIT_20_RULES_2026_12_06[pair]
                qty = round_down_decimal((stake_amount / (1.0 + cs)) / entry_px, rules["amount_step"])
                notional = qty * entry_px
                if qty < rules["min_amount"] or notional < rules["min_notional"]:
                    continue
                entry_fee = notional * cs
                gross_spent = notional + entry_fee
                if gross_spent > cash + 1e-9:
                    continue

                if spec is not None and sleeve_tag == spec.key:
                    sl_rel = max(-0.10, min(-0.02, -spec.sl_atr_mult * atr_pct))
                    tp_rel = min(0.25, max(0.025, spec.tp_atr_mult * atr_pct))
                    t_stop = spec.time_stop_h
                elif sleeve_tag == "donchian_4h":
                    sl_rel = max(-0.12, min(-0.025, -2.0 * atr_pct))
                    tp_rel = min(0.30, max(0.03, 4.0 * atr_pct))
                    t_stop = 120.0
                else:
                    sl_rel = max(-0.10, min(-0.02, -1.5 * atr_pct))
                    tp_rel = min(0.25, max(0.025, 3.0 * atr_pct))
                    t_stop = 96.0

                sl_px = entry_px * (1.0 + sl_rel)
                tp_px = entry_px * (1.0 + tp_rel)
                if qty * sl_px < rules["min_notional"]:
                    blocked_stop += 1
                    continue
                cash -= gross_spent
                total_fees += entry_fee
                sleeve_counts[sleeve_tag] = sleeve_counts.get(sleeve_tag, 0) + 1
                open_pos[pair] = {
                    "sleeve": sleeve_tag,
                    "signal_time": ts,
                    "entry_time": row["next_date"],
                    "entry_price": entry_px,
                    "qty": qty,
                    "gross_spent": gross_spent,
                    "entry_fee": entry_fee,
                    "entry_turnover": turnover_now,
                    "sl_price": sl_px,
                    "tp_price": tp_px,
                    "time_stop_h": t_stop,
                    "features": {"score": float(sc), "atr_pct": atr_pct, "post_drop_stage": str(row.get("post_drop_stage") or "normal")},
                }

        mtm = cash
        for pair, pos in open_pos.items():
            row = bars[pair].get(ts)
            px = float(row["close"]) if row is not None else pos["entry_price"]
            cs = _side_cost(pair, pos["entry_turnover"], dummy_cfg, pair_spreads)
            mtm += pos["qty"] * px * (1.0 - cs)
        eq_points.append((ts, mtm))

    eq_series = pd.Series({t: v for t, v in eq_points}).sort_index().resample("1D").last().ffill() if eq_points else pd.Series(dtype=float)
    diag = {
        "total_fees_usdt": round(total_fees, 4),
        "blocked_stop_notional": blocked_stop,
        "open_positions_end_count": len(open_pos),
        "ending_equity_usdt": round(float(eq_series.iloc[-1]) if not eq_series.empty else initial_wallet, 2),
    }
    return trades, eq_series, diag


def evaluate_windows_with_forward(
    trades: Sequence[SimTrade],
    daily_eq: pd.Series,
    diag: dict[str, Any],
    end_ts: pd.Timestamp,
) -> dict[str, Any]:
    subwindows = {
        label: compute_window_metrics(trades, daily_eq, s_ts, e_ts)
        for label, s_ts, e_ts in SUB_WINDOWS
    }
    forward_4d = _compute_forward_window_metrics(trades, daily_eq, end_ts)
    subwindows["2026_Forward_4d"] = forward_4d
    return {
        "dev": compute_window_metrics(trades, daily_eq, DEV_START, DEV_END),
        "oos_2026": compute_window_metrics(trades, daily_eq, OOS2026_START, OOS2026_END),
        "crash_6d": compute_window_metrics(trades, daily_eq, CRASH_START, CRASH_END),
        "forward_4d": forward_4d,
        "subwindows": subwindows,
        "diag": diag,
    }


def evaluate_passed_gate(
    result_stress: dict[str, Any],
    *,
    causality_passed: bool,
) -> dict[str, Any]:
    """Проверяет заранее зафиксированный критерий допуска гипотезы в стратегию."""
    dev = result_stress["dev"]
    oos = result_stress["oos_2026"]
    subs = result_stress["subwindows"]
    pos_halves = sum(1 for h in DEV_HALVES if float(subs[h]["ret_pct"]) > 0.0)
    checks = {
        "causality_passed": causality_passed,
        "dev_ret_gt_0": float(dev["ret_pct"]) > 0.0,
        "dev_pf_ge_115": float(dev["pf"]) >= 1.15,
        "dev_trades_ge_40": int(dev["trades"]) >= 40,
        "oos_ret_gt_0": float(oos["ret_pct"]) > 0.0,
        "oos_pf_ge_115": float(oos["pf"]) >= 1.15,
        "oos_dd_le_10": float(oos["max_dd_pct"]) <= 10.0,
        "oos_trades_ge_15": int(oos["trades"]) >= 15,
        "dev_halves_ge_3_of_5": pos_halves >= 3,
    }
    return {
        "passed_gate": all(checks.values()),
        "positive_dev_halves": pos_halves,
        "checks": checks,
    }


def run_bear_recovery_comparison(
    dfs_enriched: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    end_ts: pd.Timestamp,
    *,
    causality_passed: bool,
) -> dict[str, Any]:
    """Запускает полный сравнительный бэктест R1..R7 (standalone + plus_b1) и бенчмарков."""
    precomputed = prepare_simulation_bars(dfs_enriched, start_ts=DEV_START, end_ts=end_ts)
    profiles = {
        "wallet_200": {
            "wallet": 200.0, "standalone_stake": 8.0, "standalone_max_open": 5,
            "portfolio_stake": 10.0, "portfolio_max_open": 20, "portfolio_max_slots": 5,
        },
        "wallet_1000": {
            "wallet": 1000.0, "standalone_stake": 50.0, "standalone_max_open": 10,
            "portfolio_stake": 50.0, "portfolio_max_open": 20, "portfolio_max_slots": 10,
        },
    }

    out: dict[str, Any] = {}
    for prof_name, pcfg in profiles.items():
        w = pcfg["wallet"]
        prof_res: dict[str, Any] = {"config": pcfg, "costs": {}}
        for cm in ("base", "stress"):
            benchmarks = _compute_buy_and_hold_benchmarks(dfs_enriched, initial_wallet=w, cost_mode=cm)
            # Добавить forward_4d для Buy-and-Hold
            fee_s = 0.001 if cm == "base" else 0.0025
            for bh_name, p_sub in (("BuyHold_BTC", ["BTC/USDT"]), ("BuyHold_EW_20", list(PAIRS_20))):
                curves = []
                for p in p_sub:
                    sub = dfs_enriched[p][(dfs_enriched[p]["date"] >= FORWARD_START) & (dfs_enriched[p]["date"] <= end_ts)].copy()
                    if len(sub) >= 2:
                        s_px = sub.set_index("date")["close"].astype(float)
                        curves.append((w / len(p_sub)) * (1.0 - fee_s) * (s_px / float(s_px.iloc[0])) * (1.0 - fee_s))
                if curves:
                    tot = pd.concat(curves, axis=1).ffill().sum(axis=1)
                    benchmarks[bh_name]["forward_4d"] = {
                        "net_profit_usdt": round(float(tot.iloc[-1] - w), 2),
                        "ret_pct": round(float((tot.iloc[-1] / w - 1.0) * 100.0), 2),
                        "max_dd_pct": round(abs(float(((tot / tot.cummax()) - 1.0).min() * 100.0)), 2),
                    }

            tr_b0, eq_b0, diag_b0 = simulate_dual_regime(
                dfs_enriched,
                StrategyConfig(
                    initial_wallet=w,
                    stake_amount=pcfg["portfolio_stake"],
                    max_open_trades=pcfg["portfolio_max_open"],
                    sweep_max_slots=pcfg["portfolio_max_slots"],
                    donchian_max_slots=pcfg["portfolio_max_slots"],
                    require_executable_stop=True,
                    cost_mode=cm,
                ),
                start_ts=DEV_START,
                end_ts=end_ts,
                entry_filter=_b0_filter,
                pair_spreads=pair_spreads,
                precomputed_bars=precomputed,
            )
            benchmarks["B0_baseline_tiered_softshock"] = evaluate_windows_with_forward(tr_b0, eq_b0, diag_b0, end_ts)

            tr_b1, eq_b1, diag_b1 = simulate_bear_recovery(
                dfs_enriched, pair_spreads, precomputed,
                hyp_key=None, mode="b1_only", initial_wallet=w,
                stake_amount=pcfg["portfolio_stake"], max_open_trades=pcfg["portfolio_max_open"],
                max_slots_per_sleeve=pcfg["portfolio_max_slots"], cost_mode=cm, end_ts=end_ts,
            )
            benchmarks["B1_baseline_confluence_4"] = evaluate_windows_with_forward(tr_b1, eq_b1, diag_b1, end_ts)

            standalone: dict[str, Any] = {}
            plus_b1: dict[str, Any] = {}
            gates: dict[str, Any] = {}
            for spec in HYPOTHESIS_SPECS:
                tr_s, eq_s, diag_s = simulate_bear_recovery(
                    dfs_enriched, pair_spreads, precomputed,
                    hyp_key=spec.key, mode="standalone", initial_wallet=w,
                    stake_amount=pcfg["standalone_stake"], max_open_trades=pcfg["standalone_max_open"],
                    max_slots_per_sleeve=pcfg["standalone_max_open"], cost_mode=cm, end_ts=end_ts,
                )
                res_s = evaluate_windows_with_forward(tr_s, eq_s, diag_s, end_ts)
                standalone[spec.key] = res_s
                if cm == "stress":
                    gates[spec.key] = evaluate_passed_gate(res_s, causality_passed=causality_passed)

                tr_p, eq_p, diag_p = simulate_bear_recovery(
                    dfs_enriched, pair_spreads, precomputed,
                    hyp_key=spec.key, mode="plus_b1", initial_wallet=w,
                    stake_amount=pcfg["portfolio_stake"], max_open_trades=pcfg["portfolio_max_open"],
                    max_slots_per_sleeve=pcfg["portfolio_max_slots"], cost_mode=cm, end_ts=end_ts,
                )
                plus_b1[spec.key] = evaluate_windows_with_forward(tr_p, eq_p, diag_p, end_ts)

            prof_res["costs"][cm] = {
                "benchmarks": benchmarks,
                "standalone": standalone,
                "plus_b1": plus_b1,
                "gates": gates,
            }
        out[prof_name] = prof_res
    return out


def _sim_1h_trade(
    klines_1h: list[dict[str, Any]],
    *,
    entry_px: float,
    sl_px: float,
    tp_px: float,
    stake_usdt: float = 10.0,
) -> dict[str, Any]:
    if not klines_1h or entry_px <= 0:
        return {"status": "no_data", "gross_ret_pct": 0.0, "net_base_pct": 0.0, "net_stress_pct": 0.0}
    outcome = "time_open"
    exit_px = float(klines_1h[-1]["close"])
    hours_held = len(klines_1h)
    for idx, k in enumerate(klines_1h):
        o_px, h_px, l_px = float(k["open"]), float(k["high"]), float(k["low"])
        if o_px <= sl_px:
            outcome, exit_px, hours_held = "sl_gap", o_px, idx + 1
            break
        if o_px >= tp_px:
            outcome, exit_px, hours_held = "tp_gap", o_px, idx + 1
            break
        if l_px <= sl_px:
            outcome, exit_px, hours_held = "sl", sl_px, idx + 1
            break
        if h_px >= tp_px:
            outcome, exit_px, hours_held = "tp", tp_px, idx + 1
            break
    gross_ret = (exit_px / entry_px - 1.0) * 100.0
    net_base = gross_ret - 0.20
    net_stress = gross_ret - 0.50
    return {
        "outcome": outcome,
        "hours_held": hours_held,
        "entry_px": round(entry_px, 6),
        "exit_px": round(exit_px, 6),
        "sl_px": round(sl_px, 6),
        "tp_px": round(tp_px, 6),
        "gross_ret_pct": round(gross_ret, 2),
        "net_base_pct": round(net_base, 2),
        "net_stress_pct": round(net_stress, 2),
        "net_base_usdt_on_10": round(stake_usdt * net_base / 100.0, 3),
        "net_stress_usdt_on_10": round(stake_usdt * net_stress / 100.0, 3),
    }


def evaluate_historical_ai_buys(
    conn: Any,
    dfs_enriched: dict[str, pd.DataFrame],
    *,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Симулирует исторические AI BUY из app.ai_analyses на реальных 1h свечах Bybit."""
    from sqlalchemy import text
    from tradeai_shared.entry_liquidity import evaluate_ai_entry_liquidity
    from tradeai_shared.risk_valuation import evaluate_execution_risk_reward

    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    cutoff_1h_ms = int(pd.Timestamp(now).floor("1h").timestamp() * 1000)

    rows = conn.execute(
        text(
            """
            SELECT a.id, a.symbol, a.action, a.confidence, a.risk_check_passed,
                   a.risk_check_notes, a.trigger_source,
                   a.entry_price, a.stop_loss, a.take_profit, a.risk_reward_ratio,
                   a.created_at, a.expires_at,
                   s.price AS snap_price, s.volume_24h_usdt, s.spread_pct, s.ticker_at
            FROM app.ai_analyses a
            LEFT JOIN app.scanner_results s ON s.id = a.source_snapshot_id
            WHERE a.action = 'BUY'
            ORDER BY a.id ASC
            """
        )
    ).mappings().all()

    items: list[dict[str, Any]] = []
    eligible_count = 0
    for r in rows:
        vol = r["volume_24h_usdt"]
        spr = r["spread_pct"]
        liq = evaluate_ai_entry_liquidity(vol, spr)
        conf_ok = r["confidence"] is not None and float(r["confidence"]) >= 0.60
        risk_ok = bool(r["risk_check_passed"])
        cr = r["created_at"]
        if cr.tzinfo is None:
            cr = cr.replace(tzinfo=timezone.utc)
        cr_ts = pd.Timestamp(cr).tz_convert("UTC")
        cr_msk = (cr_ts + pd.Timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S МСК")

        reject_reasons: list[str] = []
        if not risk_ok:
            reject_reasons.append("risk_check_passed=False")
        if not conf_ok:
            reject_reasons.append(f"confidence={r['confidence']}<0.60")
        if not liq.allowed:
            reject_reasons.append(liq.reason)

        entry_px = float(r["snap_price"] or r["entry_price"] or 0.0)
        pair = str(r["symbol"])
        atr_pct = None
        rr_exec_ok = None
        rr_exec_reason = None
        if pair in dfs_enriched and entry_px > 0:
            p_df = dfs_enriched[pair]
            closed = p_df[p_df["date"] + pd.Timedelta(hours=4) <= cr_ts]
            if not closed.empty:
                atr_val = float(closed["atr_pct"].iloc[-1])
                if math.isfinite(atr_val) and atr_val > 0:
                    atr_pct = atr_val
                    stop_rel = max(-0.10, min(-0.02, -1.5 * atr_val))
                    tp_rel = min(0.25, max(0.025, 3.0 * atr_val))
                    rr_res = evaluate_execution_risk_reward(
                        entry_price=entry_px,
                        stop_price=entry_px * (1.0 + stop_rel),
                        target_price=entry_px * (1.0 + tp_rel),
                        fee_rate=0.001,
                        spread_pct=float(spr) if spr is not None else 0.02,
                        minimum_ratio=1.65,
                    )
                    rr_exec_ok = rr_res.allowed
                    rr_exec_reason = rr_res.reason
                    if not rr_exec_ok:
                        reject_reasons.append(f"exec_rr: {rr_exec_reason}")

        eligible = len(reject_reasons) == 0
        sim_llm = None
        sim_atr = None
        if eligible and entry_px > 0:
            eligible_count += 1
            start_ms = int(cr_ts.timestamp() * 1000)
            end_ms = min(cutoff_1h_ms, int((cr_ts + pd.Timedelta(hours=96)).timestamp() * 1000))
            kl = _fetch_bybit_closed_klines(pair, "60", start_ms, end_ms)
            if r["stop_loss"] and r["take_profit"]:
                sim_llm = _sim_1h_trade(kl, entry_px=entry_px, sl_px=float(r["stop_loss"]), tp_px=float(r["take_profit"]))
            if atr_pct:
                stop_rel = max(-0.10, min(-0.02, -1.5 * atr_pct))
                tp_rel = min(0.25, max(0.025, 3.0 * atr_pct))
                sim_atr = _sim_1h_trade(
                    kl,
                    entry_px=entry_px,
                    sl_px=entry_px * (1.0 + stop_rel),
                    tp_px=entry_px * (1.0 + tp_rel),
                )

        items.append(
            {
                "analysis_id": int(r["id"]),
                "symbol": pair,
                "created_at_utc": cr_ts.isoformat(),
                "created_at_msk": cr_msk,
                "trigger_source": r["trigger_source"],
                "confidence": float(r["confidence"]) if r["confidence"] is not None else None,
                "risk_check_passed": risk_ok,
                "liquidity_allowed": liq.allowed,
                "volume_24h_usdt": float(vol) if vol is not None else None,
                "spread_pct": float(spr) if spr is not None else None,
                "atr_pct_4h": round(atr_pct, 5) if atr_pct is not None else None,
                "exec_rr_allowed": rr_exec_ok,
                "eligible": eligible,
                "reject_reasons": reject_reasons,
                "sim_llm_sl_tp": sim_llm,
                "sim_atr_1_5x_3_0x_96h": sim_atr,
            }
        )

    return {
        "total_buy_analyses": len(items),
        "eligible_count": eligible_count,
        "rejected_count": len(items) - eligible_count,
        "items": items,
    }
