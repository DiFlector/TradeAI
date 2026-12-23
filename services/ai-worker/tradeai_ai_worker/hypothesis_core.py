"""Ядро воспроизводимых симуляций для проверки торговых гипотез TradeAI (Bybit Spot, dry-run/research).

Реализует:
- строгую каузальную загрузку и выравнивание OHLCV (20 пар Bybit Spot), 1d режима BTC и Fear & Greed Index;
- точную репликацию логики действующего ядра `DualRegimeBasketStrategy` (рукава `sweep_4h` и `donchian_4h`,
  кросс-рыночный `breadth`, сдвинутый 1d-режим BTC, границы SL/TP/time_stop);
- 3 модели издержек (`base`, `empirical_spread`, `stress`) и частичное неисполнение лимитных выходов;
- биржевые ограничения Bybit Spot (`min_notional=5 USDT`, `amount_step`), фиксированный и реинвестируемый капитал;
- полный набор метрик портфеля и подокна (`Dev`, `2023 H2 .. 2025 H2`, `2026 OOS`, `Crash 2026-11-30..2026-12-06`).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from tradeai_ai_worker.micro_spot_simulator import round_down_decimal

PAIRS_10: tuple[str, ...] = (
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT",
    "ADA/USDT", "LINK/USDT", "AVAX/USDT", "LTC/USDT", "SUI/USDT",
)

PAIRS_20: tuple[str, ...] = PAIRS_10 + (
    "NEAR/USDT", "TRX/USDT", "OP/USDT", "UNI/USDT", "BNB/USDT",
    "DOT/USDT", "FIL/USDT", "BCH/USDT", "XLM/USDT", "ICP/USDT",
)

DONCHIAN_TOP10_PAIRS: frozenset[str] = frozenset(PAIRS_10)

DEV_START = pd.Timestamp("2023-07-01 00:00:00+00:00")
DEV_END = pd.Timestamp("2025-12-31 23:59:59+00:00")
OOS2026_START = pd.Timestamp("2026-01-01 00:00:00+00:00")
OOS2026_END = pd.Timestamp("2026-11-29 23:59:59+00:00")
CRASH_START = pd.Timestamp("2026-11-30 00:00:00+00:00")
CRASH_END = pd.Timestamp("2026-12-06 00:00:00+00:00")

SUB_WINDOWS: tuple[tuple[str, pd.Timestamp, pd.Timestamp], ...] = (
    ("2023_H2", pd.Timestamp("2023-07-01 00:00:00+00:00"), pd.Timestamp("2023-12-31 23:59:59+00:00")),
    ("2024_H1", pd.Timestamp("2024-01-01 00:00:00+00:00"), pd.Timestamp("2024-06-30 23:59:59+00:00")),
    ("2024_H2", pd.Timestamp("2024-07-01 00:00:00+00:00"), pd.Timestamp("2024-12-31 23:59:59+00:00")),
    ("2025_H1", pd.Timestamp("2025-01-01 00:00:00+00:00"), pd.Timestamp("2025-06-30 23:59:59+00:00")),
    ("2025_H2", pd.Timestamp("2025-07-01 00:00:00+00:00"), pd.Timestamp("2025-12-31 23:59:59+00:00")),
    ("2026_OOS", OOS2026_START, OOS2026_END),
    ("2026_Crash_6d", CRASH_START, CRASH_END),
)

# Снимок ограничений Bybit Spot из app.dry_run_risk_contexts на 06.12.2026 07:58 МСК.
# Используется для проверки минимальных сумм и шага объёма; историческая неизменность за 2023-2026 не предполагается.
BYBIT_20_RULES_2026_12_06: dict[str, dict[str, float]] = {
    "ADA/USDT": {"min_amount": 0.01, "amount_step": 0.01, "price_step": 0.0001, "min_notional": 5.0},
    "AVAX/USDT": {"min_amount": 0.001, "amount_step": 0.001, "price_step": 0.001, "min_notional": 5.0},
    "BCH/USDT": {"min_amount": 0.0001, "amount_step": 0.0001, "price_step": 0.01, "min_notional": 5.0},
    "BNB/USDT": {"min_amount": 0.0001, "amount_step": 0.0001, "price_step": 0.01, "min_notional": 5.0},
    "BTC/USDT": {"min_amount": 0.000001, "amount_step": 0.000001, "price_step": 0.1, "min_notional": 5.0},
    "DOGE/USDT": {"min_amount": 0.1, "amount_step": 0.1, "price_step": 0.00001, "min_notional": 5.0},
    "DOT/USDT": {"min_amount": 0.001, "amount_step": 0.001, "price_step": 0.0001, "min_notional": 5.0},
    "ETH/USDT": {"min_amount": 0.00001, "amount_step": 0.00001, "price_step": 0.01, "min_notional": 5.0},
    "FIL/USDT": {"min_amount": 0.01, "amount_step": 0.01, "price_step": 0.0001, "min_notional": 5.0},
    "ICP/USDT": {"min_amount": 0.01, "amount_step": 0.01, "price_step": 0.001, "min_notional": 5.0},
    "LINK/USDT": {"min_amount": 0.001, "amount_step": 0.001, "price_step": 0.001, "min_notional": 5.0},
    "LTC/USDT": {"min_amount": 0.00001, "amount_step": 0.00001, "price_step": 0.01, "min_notional": 5.0},
    "NEAR/USDT": {"min_amount": 0.01, "amount_step": 0.01, "price_step": 0.001, "min_notional": 5.0},
    "OP/USDT": {"min_amount": 0.01, "amount_step": 0.01, "price_step": 0.00001, "min_notional": 5.0},
    "SOL/USDT": {"min_amount": 0.0001, "amount_step": 0.0001, "price_step": 0.01, "min_notional": 5.0},
    "SUI/USDT": {"min_amount": 0.01, "amount_step": 0.01, "price_step": 0.0001, "min_notional": 5.0},
    "TRX/USDT": {"min_amount": 0.01, "amount_step": 0.01, "price_step": 0.0001, "min_notional": 5.0},
    "UNI/USDT": {"min_amount": 0.01, "amount_step": 0.01, "price_step": 0.001, "min_notional": 5.0},
    "XLM/USDT": {"min_amount": 0.1, "amount_step": 0.1, "price_step": 0.0001, "min_notional": 5.0},
    "XRP/USDT": {"min_amount": 0.01, "amount_step": 0.01, "price_step": 0.0001, "min_notional": 5.0},
}


@dataclass(frozen=True)
class SimTrade:
    pair: str
    sleeve: str
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    stake_usdt: float
    qty: float
    net_pnl: float
    net_ret: float
    fee_paid_usdt: float
    exit_reason: str
    hold_hours: float
    features: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class StrategyConfig:
    initial_wallet: float = 1000.0
    stake_amount: float = 50.0
    proportional_pct: float | None = None
    max_order_quote: float | None = None
    max_open_trades: int = 20
    sweep_max_slots: int = 10
    donchian_max_slots: int = 10
    cost_mode: str = "base"  # "base" | "empirical_spread" | "stress" | "custom"
    fee_per_side: float = 0.001
    slip_per_side: float = 0.0
    enforce_bybit_rules: bool = True
    require_executable_stop: bool = False
    enable_sweep: bool = True
    enable_donchian: bool = True
    enable_shock_support: bool = False
    shock_max_slots: int = 10
    tp_fill_prob: float = 1.0  # Для анализа чувствительности лимитного неисполнения TP (<1.0)
    seed: int = 42


def _to_utc_ns(series: Any) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.as_unit("ns")


def load_ohlcv_feather(data_dir: Path, pair: str, tf: str) -> pd.DataFrame:
    path = data_dir / f"{pair.replace('/', '_')}-{tf}.feather"
    if not path.is_file():
        raise FileNotFoundError(f"Не найден OHLCV файл: {path}")
    df = pd.read_feather(path)
    df["date"] = _to_utc_ns(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return df


def load_fear_and_greed_df(path: Path) -> pd.DataFrame:
    """Загружает Fear & Greed Index и подготавливает строго каузальное выравнивание с lag=1d."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw["data"] if isinstance(raw, dict) and "data" in raw else raw
    df = pd.DataFrame(rows)
    df["date"] = _to_utc_ns(pd.to_datetime(df["timestamp"], unit="s", utc=True)).dt.floor("D")
    df["value"] = pd.to_numeric(df["value"], errors="coerce").astype(float)
    df = df.sort_values("date").drop_duplicates("date", keep="last")
    full_idx = pd.date_range(df["date"].min(), df["date"].max(), freq="1D", tz="UTC", unit="ns")
    df = df.set_index("date").reindex(full_idx).ffill().rename_axis("date").reset_index()
    df["date"] = _to_utc_ns(df["date"])
    df["fng_value"] = df["value"]
    df["fng_ma3"] = df["fng_value"].rolling(3, min_periods=1).mean()
    df["fng_ma7"] = df["fng_value"].rolling(7, min_periods=1).mean()
    df["fng_prev1"] = df["fng_value"].shift(1)
    df["fng_delta_1d"] = df["fng_value"] - df["fng_prev1"]
    df["fng_delta_3d"] = df["fng_value"] - df["fng_value"].shift(3)
    df["fng_delta_7d"] = df["fng_value"] - df["fng_value"].shift(7)
    # Строго каузально без lookahead: дневной индекс за день D становится гарантированно доступен к D+1 00:00 UTC.
    df["avail_date_1d"] = _to_utc_ns(df["date"] + pd.Timedelta(days=1))
    # Режим оперативного сбора (в БД воркер записывает значение около D 00:02-00:19 UTC): D + 1h.
    df["avail_date_1h"] = _to_utc_ns(df["date"] + pd.Timedelta(hours=1))
    return df


def compute_adx14(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    up_move = high - prev_high
    down_move = prev_low - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    alpha = 1.0 / period
    atr = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=high.index).ewm(alpha=alpha, adjust=False).mean() / atr.replace(0.0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=high.index).ewm(alpha=alpha, adjust=False).mean() / atr.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=alpha, adjust=False).mean()


def compute_pair_4h_indicators(df: pd.DataFrame, pair: str) -> pd.DataFrame:
    """Точно воспроизводит индикаторы DualRegimeBasketStrategy + каузальные фичи исследований."""
    out = df.copy()
    o = out["open"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    c = out["close"].astype(float)
    v = out["volume"].astype(float)

    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr14"] = tr.rolling(14, min_periods=14).mean()
    out["atr_pct"] = out["atr14"] / c.replace(0.0, np.nan)
    out["vol_ma20"] = v.rolling(20, min_periods=20).mean()
    out["vol_ratio"] = v / out["vol_ma20"].replace(0.0, np.nan)
    out["ema50"] = c.ewm(span=50, adjust=False).mean()
    out["ema20"] = c.ewm(span=20, adjust=False).mean()
    out["ema9"] = c.ewm(span=9, adjust=False).mean()
    out["adx14"] = compute_adx14(h, l, c, period=14)

    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi14"] = 100.0 - (100.0 / (1.0 + rs))

    bb_mid = c.rolling(20, min_periods=20).mean()
    bb_std = c.rolling(20, min_periods=20).std(ddof=0)
    out["bb_z"] = (c - bb_mid) / bb_std.replace(0.0, np.nan)

    rng = (h - l).replace(0.0, np.nan)
    out["lower_wick_ratio"] = ((np.minimum(o, c) - l) / rng).fillna(0.0)
    out["dist_ema50_pct"] = (c - out["ema50"]) / out["ema50"].replace(0.0, np.nan)
    out["ret_1"] = c.pct_change(1)
    out["ret_3"] = c.pct_change(3)
    out["ret_12"] = c.pct_change(12)

    # Точные сигналы DualRegimeBasketStrategy.py
    prev_low_20 = l.shift(1).rolling(20, min_periods=20).min()
    is_bull = c > o
    sweep = is_bull & (l < prev_low_20) & (c > prev_low_20) & (v > 1.3 * out["vol_ma20"])
    ctx = (v > 1.2 * out["vol_ma20"]) & ((c > out["ema50"]) | (out["rsi14"] < 38.0))
    out["sweep_ctx"] = (sweep & ctx).fillna(False).astype(int)

    # История непрерывна и валидна (точно как _valid_4h_history)
    dates = pd.to_datetime(out["date"], utc=True, errors="coerce")
    row_ok = (
        np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & np.isfinite(v)
        & (o > 0) & (h > 0) & (l > 0) & (c > 0) & (v >= 0)
        & (h >= np.maximum(o, c)) & (l <= np.minimum(o, c))
        & dates.notna() & ~dates.duplicated(keep=False)
    )
    contiguous = dates.diff().eq(pd.Timedelta(hours=4))
    out["valid_4h"] = (
        row_ok.rolling(21, min_periods=21).sum().eq(21)
        & contiguous.rolling(20, min_periods=20).sum().eq(20)
    ).fillna(False)

    out["donch_high40"] = h.shift(1).rolling(40, min_periods=40).max()
    if pair in DONCHIAN_TOP10_PAIRS:
        out["donch_sig"] = ((c > out["donch_high40"]) & (out["vol_ratio"] >= 1.1)).fillna(False).astype(int)
    else:
        out["donch_sig"] = 0

    # Каузальный оборот за 24 часа (6 закрытых 4h свечей) и медиана за прошлые 20 дней
    quote_vol = c * v
    out["turnover_24h"] = quote_vol.rolling(6, min_periods=6).sum()
    out["turnover_20d_med"] = out["turnover_24h"].shift(1).rolling(120, min_periods=30).median()
    out["rel_turnover_20d"] = out["turnover_24h"] / out["turnover_20d_med"].replace(0.0, np.nan)
    out["log_turnover_24h"] = np.log10(out["turnover_24h"].clip(lower=1.0))

    # Price-shock proxy (для Блока 1B): резкий обвал на повышенном объёме + подтверждение удержания поддержки
    shock = ((out["ret_1"] <= -0.04) | (out["ret_3"] <= -0.07)) & (out["vol_ratio"] >= 1.5)
    out["price_shock"] = shock.fillna(False).astype(int)
    out = _compute_shock_support_signals(out)
    return out


def _compute_shock_support_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Каузальный детектор «резкое падение -> удержание поддержки -> подтверждённая бычья свеча»."""
    n = len(df)
    shock = df["price_shock"].to_numpy(dtype=int)
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)

    bars_since = np.full(n, 9999, dtype=int)
    in_shock_12h = np.zeros(n, dtype=bool)
    in_shock_24h = np.zeros(n, dtype=bool)
    support_hold_sig = np.zeros(n, dtype=int)

    last_shock_idx = -9999
    shock_low = np.nan
    triggered_for_shock = True

    for i in range(n):
        if shock[i] == 1:
            last_shock_idx = i
            start_w = max(0, i - 2)
            shock_low = float(np.nanmin(l[start_w : i + 1]))
            triggered_for_shock = False
            bars_since[i] = 0
        else:
            dist = i - last_shock_idx
            bars_since[i] = dist
            if 1 <= dist <= 3:
                in_shock_12h[i] = True
            if 1 <= dist <= 6:
                in_shock_24h[i] = True
            if (not triggered_for_shock) and (1 <= dist <= 6) and i >= 1 and math.isfinite(shock_low):
                post_min = float(np.nanmin(l[last_shock_idx + 1 : i + 1]))
                if post_min >= shock_low * 0.985 and c[i] >= shock_low and c[i] > o[i] and c[i] > h[i - 1]:
                    support_hold_sig[i] = 1
                    triggered_for_shock = True

    df["bars_since_shock"] = bars_since
    df["shock_cooldown_6h"] = (bars_since >= 1) & (bars_since <= 1)
    df["shock_cooldown_12h"] = (bars_since >= 1) & (bars_since <= 3)
    df["shock_cooldown_24h"] = (bars_since >= 1) & (bars_since <= 6)
    df["shock_support_sig"] = support_hold_sig
    return df


def attach_btc_1d_and_fng(
    df: pd.DataFrame,
    btc_1d: pd.DataFrame,
    fng_df: pd.DataFrame | None = None,
    *,
    fng_avail_col: str = "avail_date_1d",
) -> pd.DataFrame:
    """Точно воспроизводит выравнивание 1d режима BTC из DualRegimeBasketStrategy и каузальный F&G."""
    b = btc_1d[["date", "close"]].copy()
    b["date"] = _to_utc_ns(b["date"])
    b = b.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    dc = pd.to_numeric(b["close"], errors="coerce")
    valid_d = np.isfinite(dc) & (dc > 0)
    continuous = b["date"].diff().eq(pd.Timedelta(days=1))
    ready = valid_d.rolling(200, min_periods=200).sum().eq(200) & continuous.rolling(199, min_periods=199).sum().eq(199)
    b["ema200"] = dc.ewm(span=200, adjust=False, min_periods=200).mean()
    b["btc_1d_bull_200"] = np.where(ready, (dc > b["ema200"]).astype(float), np.nan)
    b["btc_1d_dist200"] = np.where(ready, (dc - b["ema200"]) / b["ema200"].replace(0.0, np.nan), np.nan)
    # В DualRegimeBasketStrategy.py свеча 1d[D 00:00] и 4h[D+1 - 4h = D 20:00] закрываются одновременно в D+1 00:00.
    b["avail_4h_date"] = _to_utc_ns(b["date"] + pd.Timedelta(hours=20))

    left_df = df.copy()
    left_df["date"] = _to_utc_ns(left_df["date"])
    merged = pd.merge_asof(
        left_df.sort_values("date"),
        b[["avail_4h_date", "btc_1d_bull_200", "btc_1d_dist200"]].sort_values("avail_4h_date"),
        left_on="date",
        right_on="avail_4h_date",
        direction="backward",
        tolerance=pd.Timedelta(hours=24),
    ).drop(columns=["avail_4h_date"])
    if fng_df is not None and not fng_df.empty:
        f_cols = [fng_avail_col, "fng_value", "fng_ma3", "fng_ma7", "fng_delta_1d", "fng_delta_3d", "fng_delta_7d"]
        f_sub = fng_df[f_cols].sort_values(fng_avail_col).copy()
        f_sub[fng_avail_col] = _to_utc_ns(f_sub[fng_avail_col])
        # Сигнал на 4h свече [date, date+4h) принимается при её закрытии в date+4h
        merged["_decision_ts"] = _to_utc_ns(merged["date"] + pd.Timedelta(hours=4))
        merged = pd.merge_asof(
            merged.sort_values("_decision_ts"),
            f_sub,
            left_on="_decision_ts",
            right_on=fng_avail_col,
            direction="backward",
            tolerance=pd.Timedelta(days=3),
        ).drop(columns=["_decision_ts", fng_avail_col])
    return merged.sort_values("date").reset_index(drop=True)


def add_cross_sweep_breadth(
    dfs: dict[str, pd.DataFrame],
    *,
    eligible_col: str | None = None,
    out_col: str = "sweep_breadth",
) -> None:
    """Считает число пар с одновременным sweep_ctx и полноту истории по корзине."""
    sig_frames = []
    valid_frames = []
    for pair, df in dfs.items():
        idx_df = df.set_index("date")
        s = idx_df["sweep_ctx"].astype(int)
        if eligible_col is not None and eligible_col in idx_df.columns:
            s = s.where(idx_df[eligible_col].astype(bool), 0)
        sig_frames.append(s.rename(pair))
        valid_frames.append(idx_df["valid_4h"].astype(bool).rename(pair))

    mat_sig = pd.concat(sig_frames, axis=1).fillna(0).astype(int)
    mat_val = pd.concat(valid_frames, axis=1).fillna(False).astype(bool)
    breadth = mat_sig.sum(axis=1)
    complete = mat_val.all(axis=1)

    n_pairs = len(dfs)
    base_req = 3 if n_pairs >= 15 else min(2, n_pairs)
    for pair, df in dfs.items():
        df[out_col] = df["date"].map(breadth).fillna(0).astype(int)
        df["breadth_complete"] = df["date"].map(complete).fillna(False).astype(bool)
        bull = df["btc_1d_bull_200"]
        df["eff_breadth_req"] = np.where(bull == 1.0, base_req, min(n_pairs, base_req + 1))


def load_full_20pair_bundle(
    data_dir: Path,
    fng_path: Path,
    *,
    fng_avail_col: str = "avail_date_1d",
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Загружает и готовит все 20 пар Bybit Spot (4h) + BTC 1d + F&G."""
    btc_1d = load_ohlcv_feather(data_dir, "BTC/USDT", "1d")
    fng_df = load_fear_and_greed_df(fng_path)
    dfs: dict[str, pd.DataFrame] = {}
    for pair in PAIRS_20:
        raw = load_ohlcv_feather(data_dir, pair, "4h")
        ind = compute_pair_4h_indicators(raw, pair)
        dfs[pair] = attach_btc_1d_and_fng(ind, btc_1d, fng_df, fng_avail_col=fng_avail_col)
    add_cross_sweep_breadth(dfs)
    return dfs, fng_df


def _side_cost(
    pair: str,
    turnover_24h: float,
    cfg: StrategyConfig,
    pair_spreads: dict[str, float] | None,
) -> float:
    if cfg.cost_mode == "base":
        return 0.001
    if cfg.cost_mode == "stress":
        return 0.0025
    if cfg.cost_mode == "empirical_spread":
        med_spr_pct = (pair_spreads or {}).get(pair, 0.04)
        half_spread = (med_spr_pct / 100.0) * 0.5
        tv = turnover_24h if (turnover_24h is not None and math.isfinite(turnover_24h)) else 5_000_000.0
        slip_bps = min(20.0, 2.0 * math.sqrt(1_000_000.0 / max(tv, 100_000.0)))
        return 0.001 + half_spread + (slip_bps / 10_000.0)
    return cfg.fee_per_side + cfg.slip_per_side


def prepare_simulation_bars(
    dfs: dict[str, pd.DataFrame],
    *,
    start_ts: pd.Timestamp = DEV_START,
    end_ts: pd.Timestamp = CRASH_END,
) -> tuple[list[pd.Timestamp], dict[str, dict[pd.Timestamp, dict[str, Any]]]]:
    """Предвычисляет индекс баров и `next_open` для быстрого многократного прогона симулятора."""
    all_dates_set: set[pd.Timestamp] = set()
    bars: dict[str, dict[pd.Timestamp, dict[str, Any]]] = {}
    pad_end = end_ts + pd.Timedelta(hours=8)
    for pair, df in dfs.items():
        sub = df[(df["date"] >= start_ts - pd.Timedelta(hours=8)) & (df["date"] <= pad_end)].reset_index(drop=True)
        d_list = sub["date"].tolist()
        all_dates_set.update(d for d in d_list if start_ts <= d <= end_ts)
        pair_map: dict[pd.Timestamp, dict[str, Any]] = {}
        recs = sub.to_dict("records")
        for i in range(len(recs) - 1):
            cur = recs[i]
            nxt = recs[i + 1]
            if (nxt["date"] - cur["date"]) == pd.Timedelta(hours=4):
                cur["next_open"] = float(nxt["open"])
                cur["next_date"] = nxt["date"]
            else:
                cur["next_open"] = np.nan
                cur["next_date"] = None
            pair_map[cur["date"]] = cur
        if recs:
            last = recs[-1]
            last["next_open"] = np.nan
            last["next_date"] = None
            pair_map[last["date"]] = last
        bars[pair] = pair_map
    return sorted(all_dates_set), bars


def simulate_dual_regime(
    dfs: dict[str, pd.DataFrame],
    cfg: StrategyConfig,
    *,
    start_ts: pd.Timestamp = DEV_START,
    end_ts: pd.Timestamp = CRASH_END,
    entry_filter: Callable[[str, dict[str, Any]], bool] | None = None,
    stake_multiplier_fn: Callable[[str, dict[str, Any]], float] | None = None,
    breadth_col: str = "sweep_breadth",
    pair_spreads: dict[str, float] | None = None,
    ml_probs: dict[tuple[str, pd.Timestamp], float] | None = None,
    ml_threshold: float = 0.50,
    compute_equity_curve: bool = True,
    precomputed_bars: tuple[list[pd.Timestamp], dict[str, dict[pd.Timestamp, dict[str, Any]]]] | None = None,
) -> tuple[list[SimTrade], pd.Series, dict[str, Any]]:
    """
    Точная побарная симуляция DualRegimeBasketStrategy на корзине 20 пар:
    - сигнал оценивается строго по закрытой свече `t`;
    - вход по `open[t+1]` с реальным учётом свободного баланса и разделения слотов;
    - внутри свечи сначала проверяется гэп на открытии (SL/TP), затем SL раньше TP;
    - проверяются правила Bybit Spot (`amount_step`, `min_notional = 5 USDT`).
    """
    pair_list = list(dfs.keys())
    if precomputed_bars is not None:
        raw_timeline, bars = precomputed_bars
        timeline = [t for t in raw_timeline if start_ts <= t <= end_ts]
    else:
        timeline, bars = prepare_simulation_bars(dfs, start_ts=start_ts, end_ts=end_ts)
    rng = np.random.default_rng(cfg.seed)

    cash = float(cfg.initial_wallet)
    open_pos: dict[str, dict[str, Any]] = {}
    trades: list[SimTrade] = []
    eq_points: list[tuple[pd.Timestamp, float]] = []
    total_fees = 0.0
    blocked_min_notional = 0
    blocked_stop_notional = 0
    skipped_tp_fills = 0
    equity_estimate = float(cfg.initial_wallet)

    for ts in timeline:
        # 1. Проверка выходов по открытым позициям
        to_close: list[str] = []
        for pair, pos in open_pos.items():
            row = bars[pair].get(ts)
            if row is None:
                continue
            if ts < pos["entry_time"]:
                continue
            bar_open = float(row["open"])
            bar_high = float(row["high"])
            bar_low = float(row["low"])
            bar_close = float(row["close"])
            age_h = (ts + pd.Timedelta(hours=4) - pos["entry_time"]).total_seconds() / 3600.0

            exit_price: float | None = None
            reason = ""
            # Гэп на открытии против позиции / в сторону цели
            if bar_open <= pos["sl_price"]:
                exit_price = bar_open
                reason = "sl_gap"
            elif bar_open >= pos["tp_price"] and (cfg.tp_fill_prob >= 1.0 or rng.random() < cfg.tp_fill_prob):
                exit_price = bar_open
                reason = "tp_gap"
            elif bar_low <= pos["sl_price"]:
                exit_price = pos["sl_price"]
                reason = "sl"
            elif bar_high >= pos["tp_price"]:
                if cfg.tp_fill_prob >= 1.0 or rng.random() < cfg.tp_fill_prob:
                    exit_price = pos["tp_price"]
                    reason = "tp"
                else:
                    skipped_tp_fills += 1
            if exit_price is None and age_h >= pos["time_stop_h"]:
                exit_price = bar_close
                reason = "time_stop"

            if exit_price is not None:
                cost_s = _side_cost(pair, float(row.get("turnover_24h") or pos["entry_turnover"]), cfg, pair_spreads)
                gross = pos["qty"] * exit_price
                exit_fee = gross * cost_s
                net_proceeds = gross - exit_fee
                total_fees += exit_fee
                net_pnl = net_proceeds - pos["gross_spent"]
                net_ret = net_pnl / pos["gross_spent"] if pos["gross_spent"] > 0 else 0.0
                cash += net_proceeds
                trades.append(
                    SimTrade(
                        pair=pair,
                        sleeve=pos["sleeve"],
                        signal_time=pos["signal_time"],
                        entry_time=pos["entry_time"],
                        exit_time=ts + pd.Timedelta(hours=4) if reason == "time_stop" else ts,
                        entry_price=pos["entry_price"],
                        exit_price=float(exit_price),
                        stake_usdt=pos["gross_spent"],
                        qty=pos["qty"],
                        net_pnl=float(net_pnl),
                        net_ret=float(net_ret),
                        fee_paid_usdt=float(pos["entry_fee"] + exit_fee),
                        exit_reason=reason,
                        hold_hours=float(age_h),
                        features=pos["features"],
                    )
                )
                to_close.append(pair)
        for p in to_close:
            del open_pos[p]

        # Текущая оценка капитала для пропорционального сайзинга
        mtm_now = cash
        for pair, pos in open_pos.items():
            row = bars[pair].get(ts)
            px = float(row["close"]) if row is not None else pos["entry_price"]
            cost_s = _side_cost(pair, pos["entry_turnover"], cfg, pair_spreads)
            mtm_now += pos["qty"] * px * (1.0 - cost_s)
        equity_estimate = mtm_now

        # 2. Проверка входов по закрытой свече `ts` (исполнение по next_open в ts+4h)
        if len(open_pos) < cfg.max_open_trades and ts + pd.Timedelta(hours=4) <= end_ts:
            sleeve_counts = {"sweep_4h": 0, "donchian_4h": 0, "shock_support": 0}
            for pos in open_pos.values():
                sleeve_counts[pos["sleeve"]] = sleeve_counts.get(pos["sleeve"], 0) + 1

            for pair in pair_list:
                if pair in open_pos or len(open_pos) >= cfg.max_open_trades:
                    continue
                row = bars[pair].get(ts)
                if row is None or not math.isfinite(row.get("next_open", np.nan)):
                    continue
                atr_pct = float(row.get("atr_pct") or 0.0)
                if not math.isfinite(atr_pct) or atr_pct <= 0.0:
                    continue

                bull_1d = row.get("btc_1d_bull_200")
                bull_valid = bull_1d is not None and math.isfinite(float(bull_1d))

                is_sweep = (
                    cfg.enable_sweep
                    and int(row.get("sweep_ctx") or 0) == 1
                    and bool(row.get("breadth_complete"))
                    and bull_valid
                    and int(row.get(breadth_col) or 0) >= int(row.get("eff_breadth_req") or 99)
                )
                is_donch = (
                    cfg.enable_donchian
                    and (not is_sweep)
                    and int(row.get("donch_sig") or 0) == 1
                    and bull_valid
                    and float(bull_1d) == 1.0
                )
                is_shock = (
                    cfg.enable_shock_support
                    and (not is_sweep)
                    and (not is_donch)
                    and int(row.get("shock_support_sig") or 0) == 1
                )

                sleeve: str | None = None
                if is_sweep and sleeve_counts["sweep_4h"] < cfg.sweep_max_slots:
                    sleeve = "sweep_4h"
                elif is_donch and sleeve_counts["donchian_4h"] < cfg.donchian_max_slots:
                    sleeve = "donchian_4h"
                elif is_shock and sleeve_counts["shock_support"] < cfg.shock_max_slots:
                    sleeve = "shock_support"
                if sleeve is None:
                    continue

                if entry_filter is not None and not entry_filter(pair, {**row, "_sleeve": sleeve}):
                    continue

                if ml_probs is not None and sleeve == "sweep_4h":
                    prob = ml_probs.get((pair, ts))
                    if prob is None or prob < ml_threshold:
                        continue

                # Расчёт размера ставки
                mult = stake_multiplier_fn(pair, {**row, "_sleeve": sleeve}) if stake_multiplier_fn else 1.0
                if mult <= 0.0:
                    continue
                if cfg.proportional_pct is not None:
                    raw_stake = equity_estimate * cfg.proportional_pct * mult
                else:
                    raw_stake = cfg.stake_amount * mult
                if cfg.max_order_quote is not None:
                    raw_stake = min(raw_stake, cfg.max_order_quote)
                if raw_stake > cash:
                    continue

                entry_px = float(row["next_open"])
                if entry_px <= 0.0 or not math.isfinite(entry_px):
                    continue
                turnover_now = float(row.get("turnover_24h") or 0.0)
                cost_s = _side_cost(pair, turnover_now, cfg, pair_spreads)

                # Округление вниз до amount_step Bybit и проверка min_notional = 5 USDT
                rules = BYBIT_20_RULES_2026_12_06[pair]
                raw_qty = (raw_stake / (1.0 + cost_s)) / entry_px
                qty = round_down_decimal(raw_qty, rules["amount_step"]) if cfg.enforce_bybit_rules else raw_qty
                entry_notional = qty * entry_px
                if cfg.enforce_bybit_rules and (qty < rules["min_amount"] or entry_notional < rules["min_notional"]):
                    blocked_min_notional += 1
                    continue
                entry_fee = entry_notional * cost_s
                gross_spent = entry_notional + entry_fee
                if gross_spent > cash + 1e-9 or entry_notional <= 0.0:
                    continue

                if sleeve == "donchian_4h":
                    sl_rel = max(-0.12, min(-0.025, -2.0 * atr_pct))
                    tp_rel = min(0.30, max(0.03, 4.0 * atr_pct))
                    t_stop = 120.0
                else:
                    sl_rel = max(-0.10, min(-0.02, -1.5 * atr_pct))
                    tp_rel = min(0.25, max(0.025, 3.0 * atr_pct))
                    t_stop = 96.0

                sl_px = entry_px * (1.0 + sl_rel)
                tp_px = entry_px * (1.0 + tp_rel)
                if cfg.require_executable_stop and (qty * sl_px < rules["min_notional"]):
                    blocked_stop_notional += 1
                    continue

                cash -= gross_spent
                total_fees += entry_fee
                sleeve_counts[sleeve] += 1
                feats = {
                    "atr_pct": atr_pct,
                    "rsi14": float(row.get("rsi14") or 50.0),
                    "vol_ratio": float(row.get("vol_ratio") or 1.0),
                    "bb_z": float(row.get("bb_z") or 0.0),
                    "lower_wick_ratio": float(row.get("lower_wick_ratio") or 0.0),
                    "dist_ema50_pct": float(row.get("dist_ema50_pct") or 0.0),
                    "ret_1": float(row.get("ret_1") or 0.0),
                    "ret_3": float(row.get("ret_3") or 0.0),
                    "ret_12": float(row.get("ret_12") or 0.0),
                    "adx14": float(row.get("adx14") or 20.0),
                    "btc_1d_bull_200": float(bull_1d),
                    "btc_1d_dist200": float(row.get("btc_1d_dist200") or 0.0),
                    "sweep_breadth": float(row.get(breadth_col) or 0.0),
                    "log_turnover_24h": float(row.get("log_turnover_24h") or 6.0),
                    "rel_turnover_20d": float(row.get("rel_turnover_20d") or 1.0),
                    "fng_value": float(row.get("fng_value") or 50.0),
                    "fng_ma7": float(row.get("fng_ma7") or 50.0),
                    "fng_delta_7d": float(row.get("fng_delta_7d") or 0.0),
                }
                open_pos[pair] = {
                    "sleeve": sleeve,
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
                    "features": feats,
                }

        if compute_equity_curve:
            mtm_end = cash
            for pair, pos in open_pos.items():
                row = bars[pair].get(ts)
                px = float(row["close"]) if row is not None else pos["entry_price"]
                cost_s = _side_cost(pair, pos["entry_turnover"], cfg, pair_spreads)
                mtm_end += pos["qty"] * px * (1.0 - cost_s)
            eq_points.append((ts, mtm_end))

    if eq_points:
        eq_series = pd.Series({t: v for t, v in eq_points}).sort_index()
        daily_eq = eq_series.resample("1D").last().ffill()
    else:
        eq_series = pd.Series(dtype=float)
        daily_eq = pd.Series(dtype=float)

    open_end_info = [
        {"pair": p, "sleeve": pos["sleeve"], "entry_time": str(pos["entry_time"]), "stake_usdt": round(pos["gross_spent"], 2)}
        for p, pos in open_pos.items()
    ]
    diag = {
        "total_fees_usdt": round(total_fees, 4),
        "blocked_min_notional": blocked_min_notional,
        "blocked_stop_notional": blocked_stop_notional,
        "skipped_tp_fills": skipped_tp_fills,
        "open_positions_end_count": len(open_pos),
        "open_positions_end": open_end_info,
        "ending_free_cash_usdt": round(cash, 2),
        "ending_equity_usdt": round(float(eq_series.iloc[-1]) if not eq_series.empty else cfg.initial_wallet, 2),
    }
    return trades, daily_eq, diag


def compute_window_metrics(
    trades: Sequence[SimTrade],
    daily_eq: pd.Series,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> dict[str, Any]:
    eq = daily_eq[(daily_eq.index >= start_ts) & (daily_eq.index <= end_ts)]
    if eq.empty:
        return {
            "trades": 0, "trades_per_day": 0.0, "ret_pct": 0.0, "max_dd_pct": 0.0,
            "sharpe": 0.0, "pf": 0.0, "win_rate_pct": 0.0, "avg_hold_h": 0.0, "time_in_market_pct": 0.0,
        }
    tr = [t for t in trades if start_ts <= t.exit_time <= end_ts]
    ret_pct = (eq.iloc[-1] / eq.iloc[0] - 1.0) * 100.0 if eq.iloc[0] > 0 else 0.0
    max_dd = abs(float(((eq / eq.cummax()) - 1.0).min() * 100.0))
    dr = eq.pct_change().dropna()
    sharpe = float((dr.mean() / dr.std()) * math.sqrt(365.0)) if len(dr) > 1 and dr.std() > 0 else 0.0
    wins = [t.net_pnl for t in tr if t.net_pnl > 0]
    losses = [abs(t.net_pnl) for t in tr if t.net_pnl <= 0]
    pf = (sum(wins) / sum(losses)) if sum(losses) > 0 else (99.0 if wins else 0.0)
    win_rate = (len(wins) / len(tr) * 100.0) if tr else 0.0
    avg_hold = float(np.mean([t.hold_hours for t in tr])) if tr else 0.0

    # Оценка доли времени, когда хотя бы 1 позиция открыта в окне
    win_hours = max(1.0, (end_ts - start_ts).total_seconds() / 3600.0)
    intervals = sorted(
        (max(t.entry_time, start_ts), min(t.exit_time, end_ts))
        for t in trades
        if t.exit_time > start_ts and t.entry_time < end_ts
    )
    active_hours = 0.0
    if intervals:
        cur_s, cur_e = intervals[0]
        for ns, ne in intervals[1:]:
            if ns <= cur_e:
                if ne > cur_e:
                    cur_e = ne
            else:
                active_hours += (cur_e - cur_s).total_seconds() / 3600.0
                cur_s, cur_e = ns, ne
        active_hours += (cur_e - cur_s).total_seconds() / 3600.0
    time_in_mkt = min(100.0, (active_hours / win_hours) * 100.0)

    days = max(1, (end_ts - start_ts).days)
    return {
        "trades": len(tr),
        "trades_per_day": round(len(tr) / days, 2),
        "net_profit_usdt": round(float(eq.iloc[-1] - eq.iloc[0]), 2),
        "ret_pct": round(float(ret_pct), 2),
        "max_dd_pct": round(float(max_dd), 2),
        "sharpe": round(float(sharpe), 2),
        "pf": round(float(pf), 2),
        "win_rate_pct": round(float(win_rate), 1),
        "avg_hold_h": round(avg_hold, 1),
        "time_in_market_pct": round(float(time_in_mkt), 1),
        "fees_usdt": round(float(sum(t.fee_paid_usdt for t in tr)), 2),
    }


def evaluate_all_windows(
    trades: Sequence[SimTrade],
    daily_eq: pd.Series,
    diag: dict[str, Any],
) -> dict[str, Any]:
    out = {
        "dev": compute_window_metrics(trades, daily_eq, DEV_START, DEV_END),
        "oos_2026": compute_window_metrics(trades, daily_eq, OOS2026_START, OOS2026_END),
        "crash_6d": compute_window_metrics(trades, daily_eq, CRASH_START, CRASH_END),
        "subwindows": {
            label: compute_window_metrics(trades, daily_eq, s_ts, e_ts)
            for label, s_ts, e_ts in SUB_WINDOWS
        },
        "diag": diag,
    }
    return out
