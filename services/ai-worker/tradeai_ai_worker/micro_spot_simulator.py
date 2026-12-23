"""Исправленный исследовательский симулятор микросделок Bybit Spot (версия v2).

Устраняет дефекты предварительного скрипта `scripts/micro_spot_research.py`:
- точная Decimal-арифметика округления вниз по `basePrecision`/`quotePrecision`/`tickSize`;
- учёт единого спотового баланса (консолидация остатка `dust` при следующей продаже, с флагом абляции);
- обработка гэпов вниз через стоп и вверх через тейк, консервативный приоритет стопа на неоднозначных свечах;
- явная фиксация заблокированных по `minOrderAmt` выходов без искажения `win_rate` и без «hold until bounce»;
- разделение `free_cash_usdt`, `open_position_mark_usdt`, `dust_mark_usdt` и `liquidation_cash_usdt`;
- расчёт внутрисвечной просадки по `low`, длительности сделок, `turnover`, `profit_factor` и активных/пустых окон;
- строгий хронологический `Purged Walk-Forward` с вложенным отбором на `train`.

Модуль полностью автономен, не подключается к бирже и не размещает ордера.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from typing import Any, Literal

import numpy as np
import pandas as pd

from tradeai_ai_worker.walkforward import generate_purged_walk_forward_folds

SizingMode = Literal["fixed_5", "prop_50", "fixed_8", "prop_80", "prop_80_stop_guarded"]
TpMode = Literal["market", "limit_strict"]


@dataclass(frozen=True)
class PairRules:
    """Биржевые ограничения спотовой пары (актуальный снимок Bybit на 06.12.2026)."""

    pair: str
    base_precision: float
    quote_precision: float
    tick_size: float
    min_order_qty: float
    min_order_amt: float = 5.0


# Снимок спецификации Bybit Spot (`GET /v5/market/instruments-info?category=spot`, 06.12.2026 07:15 МСК).
# Это актуальные ограничения; историческая неизменность за 2023–2026 не подтверждена.
BYBIT_SPOT_RULES_2026_12_06: dict[str, PairRules] = {
    "BTC/USDT": PairRules("BTC/USDT", base_precision=0.000001, quote_precision=0.0000001, tick_size=0.1, min_order_qty=0.000001, min_order_amt=5.0),
    "ETH/USDT": PairRules("ETH/USDT", base_precision=0.00001, quote_precision=0.0000001, tick_size=0.01, min_order_qty=0.00001, min_order_amt=5.0),
    "SOL/USDT": PairRules("SOL/USDT", base_precision=0.0001, quote_precision=0.000001, tick_size=0.01, min_order_qty=0.0001, min_order_amt=5.0),
    "XRP/USDT": PairRules("XRP/USDT", base_precision=0.01, quote_precision=0.000001, tick_size=0.0001, min_order_qty=0.01, min_order_amt=5.0),
    "DOGE/USDT": PairRules("DOGE/USDT", base_precision=0.1, quote_precision=0.000001, tick_size=0.00001, min_order_qty=0.1, min_order_amt=5.0),
}


@dataclass(frozen=True)
class StrategySpec:
    """Заранее зафиксированное правило входа и выхода (без подбора по holdout)."""

    name: str
    family: str
    signal_col: str
    exit_signal_col: str | None = None
    tp_pct: float | None = None
    sl_pct: float | None = None
    tp_atr_mult: float | None = None
    sl_atr_mult: float | None = None
    tp_min_pct: float = 0.01
    tp_max_pct: float = 0.12
    sl_min_pct: float = 0.005
    sl_max_pct: float = 0.06
    max_hold_bars: int = 12


@dataclass(frozen=True)
class SimConfig:
    """Параметры симуляции и модели издержек."""

    initial_usdt: float = 10.0
    sizing: SizingMode = "fixed_8"
    fee_rate: float = 0.001
    slip_rate: float = 0.0005
    tp_mode: TpMode = "market"
    consolidate_dust: bool = True
    require_executable_stop: bool = False
    max_daily_loss_pct: float | None = None
    max_drawdown_pct: float | None = None
    timeframe_minutes: int = 60


DEFAULT_STRATEGIES: tuple[StrategySpec, ...] = (
    # H1: продолжение роста (пробой 20-барного максимума выше EMA50)
    StrategySpec("H1a_momentum_fixed", "H1_momentum", "momentum", tp_pct=0.010, sl_pct=0.007, max_hold_bars=12),
    StrategySpec("H1b_momentum_atr", "H1_momentum", "momentum_vol", tp_atr_mult=2.0, sl_atr_mult=1.0, tp_min_pct=0.010, tp_max_pct=0.10, sl_min_pct=0.005, sl_max_pct=0.06, max_hold_bars=24),
    # H2: покупка после отката к EMA20 выше EMA50
    StrategySpec("H2a_pullback_fixed", "H2_pullback", "pullback", tp_pct=0.010, sl_pct=0.007, max_hold_bars=12),
    StrategySpec("H2b_pullback_atr", "H2_pullback", "pullback", tp_atr_mult=2.0, sl_atr_mult=1.0, tp_min_pct=0.010, tp_max_pct=0.10, sl_min_pct=0.005, sl_max_pct=0.06, max_hold_bars=24),
    # H3: отскок после падения > 1%
    StrategySpec("H3a_rebound_c2c_fixed", "H3_rebound", "rebound_c2c", tp_pct=0.010, sl_pct=0.007, max_hold_bars=12),
    StrategySpec("H3a_rebound_c2c_atr", "H3_rebound", "rebound_c2c", tp_atr_mult=2.0, sl_atr_mult=1.0, tp_min_pct=0.010, tp_max_pct=0.10, sl_min_pct=0.005, sl_max_pct=0.06, max_hold_bars=24),
    StrategySpec("H3b_rebound_o2c_fixed", "H3_rebound", "rebound_o2c", tp_pct=0.010, sl_pct=0.007, max_hold_bars=12),
    StrategySpec("H3b_rebound_o2c_atr", "H3_rebound", "rebound_o2c", tp_atr_mult=2.0, sl_atr_mult=1.0, tp_min_pct=0.010, tp_max_pct=0.10, sl_min_pct=0.005, sl_max_pct=0.06, max_hold_bars=24),
    # H4: возврат к среднему по Bollinger + RSI
    StrategySpec("H4a_bb_rsi_mr_fixed", "H4_bb_rsi_mr", "bb_rsi_mr", exit_signal_col="bb_rsi_mr_exit", tp_pct=0.015, sl_pct=0.010, max_hold_bars=16),
    StrategySpec("H4b_bb_rsi_mr_sma", "H4_bb_rsi_mr", "bb_rsi_mr", exit_signal_col="bb_rsi_mr_exit", tp_pct=None, sl_pct=0.012, max_hold_bars=24),
    # H5: пробой после сжатия волатильности
    StrategySpec("H5_vol_squeeze_atr", "H5_vol_squeeze", "vol_squeeze", tp_atr_mult=2.5, sl_atr_mult=1.2, tp_min_pct=0.012, tp_max_pct=0.12, sl_min_pct=0.006, sl_max_pct=0.06, max_hold_bars=24),
    # H6: микро-адаптация Liquidity Sweep Pin
    StrategySpec("H6_micro_sweep_atr", "H6_micro_sweep", "micro_sweep", tp_atr_mult=2.5, sl_atr_mult=1.25, tp_min_pct=0.012, tp_max_pct=0.12, sl_min_pct=0.006, sl_max_pct=0.06, max_hold_bars=24),
    # Эталон простого правила из проекта (BaselineResearchStrategy)
    StrategySpec("B1_baseline_ema9_21", "baseline", "baseline_ema9_21", exit_signal_col="baseline_ema9_21_exit", tp_pct=0.020, sl_pct=0.020, max_hold_bars=24),
)


def round_down_decimal(value: float, step: float) -> float:
    """Строгое округление вниз до шага биржи через Decimal (без float-погрешностей)."""
    if not math.isfinite(value) or not math.isfinite(step) or step <= 0 or value <= 0:
        return 0.0
    try:
        val_d = Decimal(str(value))
        step_d = Decimal(str(step))
        return float((val_d / step_d).to_integral_value(rounding=ROUND_DOWN) * step_d)
    except (InvalidOperation, ValueError, OverflowError):
        return 0.0


def validate_ohlcv_clean(df: pd.DataFrame, *, timeframe_minutes: int) -> dict[str, Any]:
    """Проверяет целостность временного ряда OHLCV без пропусков и дубликатов."""
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], utc=True)
    work = work.sort_values("date").reset_index(drop=True)
    duplicates = int(work["date"].duplicated().sum())
    diffs = work["date"].diff().dropna()
    expected = pd.Timedelta(minutes=timeframe_minutes)
    gaps = int((diffs != expected).sum()) if not diffs.empty else 0
    ohlc = work[["open", "high", "low", "close", "volume"]]
    invalid = int(
        (
            ~np.isfinite(ohlc).all(axis=1)
            | (work[["open", "high", "low", "close"]] <= 0).any(axis=1)
            | (work["volume"] < 0)
            | (work["high"] < work[["open", "close", "low"]].max(axis=1))
            | (work["low"] > work[["open", "close", "high"]].min(axis=1))
        ).sum()
    )
    if duplicates or gaps or invalid:
        raise ValueError(
            f"Некорректный датасет OHLCV: duplicates={duplicates}, gaps={gaps}, invalid={invalid}"
        )
    return {
        "rows": len(work),
        "first_utc": work["date"].iloc[0].isoformat(),
        "last_utc": work["date"].iloc[-1].isoformat(),
        "duplicates": duplicates,
        "gaps": gaps,
        "invalid": invalid,
    }


def compute_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Рассчитывает строго каузальные индикаторы и торговые сигналы всех гипотез."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], utc=True)
    out = out.sort_values("date").reset_index(drop=True)

    o = out["open"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    c = out["close"].astype(float)
    v = out["volume"].astype(float)

    ema9 = c.ewm(span=9, adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    sma20 = c.rolling(window=20, min_periods=20).mean()
    std20 = c.rolling(window=20, min_periods=20).std(ddof=0)
    bb_upper = sma20 + 2.0 * std20
    bb_lower = sma20 - 2.0 * std20
    bb_width = (bb_upper - bb_lower) / sma20.replace(0.0, np.nan)
    bb_width_q20 = bb_width.rolling(window=100, min_periods=100).quantile(0.20)

    prev_close = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_close).abs(), (l - prev_close).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()
    atr_pct = atr14 / c.replace(0.0, np.nan)

    vol_ma20 = v.rolling(window=20, min_periods=20).mean()
    vol_ratio = v / vol_ma20.replace(0.0, np.nan)

    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi14 = 100.0 - (100.0 / (1.0 + rs))

    prev_high_20 = h.shift(1).rolling(window=20, min_periods=20).max()
    prev_low_20 = l.shift(1).rolling(window=20, min_periods=20).min()

    out["atr_pct"] = atr_pct
    out["ema9"] = ema9
    out["ema20"] = ema20
    out["ema21"] = ema21
    out["ema50"] = ema50
    out["sma20"] = sma20
    out["rsi14"] = rsi14

    out["momentum"] = ((c > prev_high_20) & (c > ema50)).fillna(False)
    out["momentum_vol"] = (out["momentum"] & (vol_ratio > 1.1) & atr_pct.notna()).fillna(False)
    out["pullback"] = ((c > ema50) & (c.shift(1) < ema20.shift(1)) & (c > ema20) & atr_pct.notna()).fillna(False)
    out["rebound_c2c"] = ((c.shift(1) / c.shift(2) < 0.99) & (c > h.shift(1)) & atr_pct.notna()).fillna(False)
    out["rebound_o2c"] = ((c.shift(1) / o.shift(1) < 0.99) & (c > h.shift(1)) & atr_pct.notna()).fillna(False)
    out["bb_rsi_mr"] = (((c < bb_lower) | (l < bb_lower)) & (rsi14 < 30.0) & (c > o)).fillna(False)
    out["bb_rsi_mr_exit"] = (c >= sma20).fillna(False)
    out["vol_squeeze"] = (
        ((bb_width <= bb_width_q20) | (bb_width.shift(1) <= bb_width_q20.shift(1)))
        & (c > bb_upper)
        & (vol_ratio > 1.3)
        & atr_pct.notna()
    ).fillna(False)
    out["micro_sweep"] = (
        (c > o)
        & (l < prev_low_20)
        & (c > prev_low_20)
        & (vol_ratio > 1.3)
        & ((c > ema50) | (rsi14 < 38.0))
        & atr_pct.notna()
    ).fillna(False)
    out["baseline_ema9_21"] = ((ema9 > ema21) & (ema9.shift(1) <= ema21.shift(1))).fillna(False)
    out["baseline_ema9_21_exit"] = ((ema9 < ema21) & (ema9.shift(1) >= ema21.shift(1))).fillna(False)
    return out


def verify_signal_causality(
    raw_df: pd.DataFrame,
    signal_cols: list[str] | tuple[str, ...],
    sample_indices: list[int],
) -> bool:
    """Проверяет, что изменение любых будущих свечей > t не меняет сигналы на индексе t."""
    base = compute_signals(raw_df)
    for idx in sample_indices:
        if idx < 0 or idx >= len(raw_df) - 1:
            continue
        truncated = compute_signals(raw_df.iloc[: idx + 1].copy())
        perturbed = raw_df.copy()
        perturbed.loc[idx + 1 :, ["open", "high", "low", "close"]] *= 1.75
        perturbed.loc[idx + 1 :, "volume"] *= 3.0
        mutated = compute_signals(perturbed)
        for col in signal_cols:
            if bool(base.loc[idx, col]) != bool(truncated.loc[idx, col]):
                return False
            if bool(base.loc[idx, col]) != bool(mutated.loc[idx, col]):
                return False
    return True


def _resolve_targets(spec: StrategySpec, entry_price: float, atr_pct: float | None) -> tuple[float | None, float | None]:
    """Вычисляет уровни SL и TP от цены входа на основании фиксированных % или ATR14."""
    sl_dist = spec.sl_pct
    if sl_dist is None and spec.sl_atr_mult is not None and atr_pct is not None and math.isfinite(atr_pct):
        sl_dist = min(spec.sl_max_pct, max(spec.sl_min_pct, spec.sl_atr_mult * atr_pct))

    tp_dist = spec.tp_pct
    if tp_dist is None and spec.tp_atr_mult is not None and atr_pct is not None and math.isfinite(atr_pct):
        tp_dist = min(spec.tp_max_pct, max(spec.tp_min_pct, spec.tp_atr_mult * atr_pct))

    stop = entry_price * (1.0 - sl_dist) if sl_dist is not None else None
    target = entry_price * (1.0 + tp_dist) if tp_dist is not None else None
    return stop, target


def _compute_stake(sizing: SizingMode, free_cash: float, mark_equity: float, rules: PairRules) -> float:
    if sizing == "fixed_5":
        raw = 5.0
    elif sizing == "prop_50":
        raw = min(free_cash, mark_equity * 0.50)
    elif sizing == "fixed_8":
        raw = 8.0
    elif sizing in ("prop_80", "prop_80_stop_guarded"):
        raw = min(free_cash, mark_equity * 0.80)
    else:
        raise ValueError(f"Неизвестный режим sizing: {sizing}")
    return round_down_decimal(raw, rules.quote_precision)


def _compute_windows_and_drawdowns(
    *,
    initial_usdt: float,
    dates_index: pd.DatetimeIndex | None,
    eq_close: list[float],
    eq_low: list[float],
    closed_bars: list[pd.Timestamp],
    active_flags: list[bool],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    compute_windows: bool = True,
) -> dict[str, Any]:
    close_arr = np.asarray([initial_usdt, *eq_close], dtype=float)
    low_arr = np.asarray([initial_usdt, *eq_low], dtype=float)
    peak_close = np.maximum.accumulate(close_arr)
    dd_close = float(-np.min(close_arr / peak_close - 1.0) * 100.0) if len(close_arr) else 0.0
    dd_intrabar = float(-np.min(low_arr / peak_close - 1.0) * 100.0) if len(low_arr) else 0.0
    dd_intrabar = max(dd_intrabar, dd_close)

    if not compute_windows or dates_index is None:
        return {
            "max_drawdown_close_pct": round(dd_close, 4),
            "max_drawdown_intrabar_low_pct": round(dd_intrabar, 4),
        }

    series = pd.Series(eq_close, index=dates_index)
    active_s = pd.Series(active_flags, index=dates_index)
    closed_idx = pd.DatetimeIndex(closed_bars) if closed_bars else pd.DatetimeIndex([], tz="UTC")

    windows: list[dict[str, Any]] = []
    begin = start_ts
    prior = initial_usdt
    while begin < end_ts:
        w_end = min(begin + pd.Timedelta(days=14), end_ts)
        mask = (series.index >= begin) & (series.index < w_end)
        part = series.loc[mask]
        if not part.empty:
            end_val = float(part.iloc[-1])
            w_trades = int(((closed_idx >= begin) & (closed_idx < w_end)).sum()) if not closed_idx.empty else 0
            w_active_bars = int(active_s.loc[mask].sum())
            windows.append(
                {
                    "start_utc": begin.isoformat(),
                    "end_utc": w_end.isoformat(),
                    "return_pct": round(100.0 * (end_val / prior - 1.0), 4),
                    "closed_trades": w_trades,
                    "active_bars": w_active_bars,
                }
            )
            prior = end_val
        begin = w_end

    active_windows = [w for w in windows if w["closed_trades"] > 0 or w["active_bars"] > 0]
    return {
        "max_drawdown_close_pct": round(dd_close, 4),
        "max_drawdown_intrabar_low_pct": round(dd_intrabar, 4),
        "windows": windows,
        "windows_total": len(windows),
        "windows_positive_all": sum(1 for w in windows if w["return_pct"] > 0),
        "active_windows_total": len(active_windows),
        "active_windows_positive": sum(1 for w in active_windows if w["return_pct"] > 0),
    }


def simulate_strategy(
    df_with_signals: pd.DataFrame,
    *,
    rules: PairRules,
    spec: StrategySpec,
    cfg: SimConfig,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    include_trades: bool = False,
    compute_windows: bool = True,
) -> dict[str, Any]:
    """Исполняет одну стратегию на [start_ts, end_ts) с учётом всех правил спота."""
    view = df_with_signals[
        (df_with_signals["date"] >= start_ts - pd.Timedelta(minutes=cfg.timeframe_minutes))
        & (df_with_signals["date"] < end_ts)
    ].reset_index(drop=True)
    if len(view) < 2:
        raise ValueError("Недостаточно свечей в заданном диапазоне для симуляции.")

    require_stop_guard = cfg.require_executable_stop or (cfg.sizing == "prop_80_stop_guarded")

    free_cash = float(cfg.initial_usdt)
    qty = 0.0
    dust = 0.0
    entry_price = 0.0
    entry_stake = 0.0
    entry_bar_idx = -1
    entry_ts: pd.Timestamp | None = None
    entry_dust_before = 0.0
    stop_price: float | None = None
    target_price: float | None = None
    age = 0
    pending_exit = False

    fees_usdt = 0.0
    est_slip_usdt = 0.0
    turnover_usdt = 0.0
    held_bars = 0
    ambiguous_candles = 0
    blocked_entry_min_order = 0
    blocked_entry_insufficient_cash = 0
    blocked_entry_unexecutable_stop = 0
    blocked_entry_risk_limit = 0
    blocked_exit_min_order = 0

    peak_equity = float(cfg.initial_usdt)
    current_day = None
    day_start_equity = float(cfg.initial_usdt)

    trade_pnls: list[float] = []
    trade_durations_h: list[float] = []
    exit_reason_counts: dict[str, int] = {}
    trades_log: list[dict[str, Any]] = []
    closed_bars: list[pd.Timestamp] = []

    eq_close: list[float] = []
    eq_low: list[float] = []
    active_flags: list[bool] = []

    date_col = view["date"]
    day_arr = date_col.dt.floor("D").astype("int64").to_numpy()
    open_arr = view["open"].to_numpy(dtype=float)
    high_arr = view["high"].to_numpy(dtype=float)
    low_arr = view["low"].to_numpy(dtype=float)
    close_arr = view["close"].to_numpy(dtype=float)
    vol_arr = view["volume"].to_numpy(dtype=float)
    atr_arr = view["atr_pct"].to_numpy(dtype=float)
    sig_arr = view[spec.signal_col].to_numpy(dtype=bool)
    exit_sig_arr = view[spec.exit_signal_col].to_numpy(dtype=bool) if spec.exit_signal_col else None

    n_rows = len(view)
    for i in range(1, n_rows):
        bar_day = int(day_arr[i])
        bar_open = float(open_arr[i])
        bar_high = float(high_arr[i])
        bar_low = float(low_arr[i])
        bar_close = float(close_arr[i])
        bar_vol = float(vol_arr[i])

        mark_at_open = free_cash + (qty + dust) * bar_open
        if current_day != bar_day:
            current_day = bar_day
            day_start_equity = mark_at_open

        entered_this_bar = False

        # Вход по сигналу закрытой предыдущей свечи на открытии текущей
        if qty == 0.0 and bool(sig_arr[i - 1]) and float(vol_arr[i - 1]) > 0.0 and bar_vol > 0.0:
            # Проверка дневного лимита убытка и общей просадки (если заданы)
            risk_blocked = False
            if cfg.max_drawdown_pct is not None and peak_equity > 0:
                dd_now = (peak_equity - mark_at_open) / peak_equity * 100.0
                if dd_now >= cfg.max_drawdown_pct:
                    risk_blocked = True
            if cfg.max_daily_loss_pct is not None and day_start_equity > 0:
                daily_loss = (day_start_equity - mark_at_open) / day_start_equity * 100.0
                if daily_loss >= cfg.max_daily_loss_pct:
                    risk_blocked = True

            if risk_blocked:
                blocked_entry_risk_limit += 1
            else:
                stake = _compute_stake(cfg.sizing, free_cash, mark_at_open, rules)
                if stake < rules.min_order_amt:
                    blocked_entry_min_order += 1
                elif stake > free_cash + 1e-12:
                    blocked_entry_insufficient_cash += 1
                else:
                    buy_price = bar_open * (1.0 + cfg.slip_rate)
                    qty_gross = stake / buy_price
                    qty_net = qty_gross * (1.0 - cfg.fee_rate)
                    prev_atr_val = float(atr_arr[i - 1])
                    prev_atr = prev_atr_val if math.isfinite(prev_atr_val) else None
                    cand_stop, cand_target = _resolve_targets(spec, buy_price, prev_atr)

                    stop_unexecutable = False
                    if require_stop_guard and cand_stop is not None:
                        avail_base = qty_net + (dust if cfg.consolidate_dust else 0.0)
                        sell_qty_at_stop = round_down_decimal(avail_base, rules.base_precision)
                        stop_sell_px = cand_stop * (1.0 - cfg.slip_rate)
                        if sell_qty_at_stop < rules.min_order_qty or sell_qty_at_stop * stop_sell_px < rules.min_order_amt:
                            stop_unexecutable = True

                    if stop_unexecutable:
                        blocked_entry_unexecutable_stop += 1
                    else:
                        free_cash -= stake
                        qty = qty_net
                        entry_price = buy_price
                        entry_stake = stake
                        entry_bar_idx = i
                        entry_ts = pd.Timestamp(date_col.iat[i]) if include_trades else None
                        entry_dust_before = dust if cfg.consolidate_dust else 0.0
                        stop_price = cand_stop
                        target_price = cand_target
                        if target_price is not None and cfg.tp_mode == "limit_strict":
                            target_price = round_down_decimal(target_price, rules.tick_size)
                        age = 0
                        pending_exit = False
                        fees_usdt += stake * cfg.fee_rate
                        est_slip_usdt += stake * cfg.slip_rate
                        turnover_usdt += stake
                        entered_this_bar = True

        was_active = qty > 0.0 or entered_this_bar
        if qty > 0.0:
            held_bars += 1
            age += 1
            raw_exit_px: float | None = None
            exit_reason: str | None = None
            apply_exit_slip = True

            if pending_exit:
                raw_exit_px = bar_open
                exit_reason = "delayed_exit_after_min_block"
            elif stop_price is not None and bar_open <= stop_price:
                raw_exit_px = bar_open
                exit_reason = "stop_loss_gap"
            elif target_price is not None and bar_open >= target_price:
                raw_exit_px = bar_open
                exit_reason = "take_profit_gap"
                apply_exit_slip = (cfg.tp_mode == "market")
            else:
                low_hit = stop_price is not None and bar_low <= stop_price
                if cfg.tp_mode == "limit_strict":
                    high_hit = target_price is not None and bar_high > target_price
                else:
                    high_hit = target_price is not None and bar_high >= target_price

                if low_hit and high_hit:
                    ambiguous_candles += 1
                    raw_exit_px = stop_price
                    exit_reason = "stop_loss_ambiguous"
                elif low_hit:
                    raw_exit_px = stop_price
                    exit_reason = "stop_loss"
                elif high_hit:
                    raw_exit_px = target_price
                    exit_reason = "take_profit"
                    apply_exit_slip = (cfg.tp_mode == "market")
                elif exit_sig_arr is not None and bool(exit_sig_arr[i]):
                    raw_exit_px = bar_close
                    exit_reason = "signal_exit"
                elif age >= spec.max_hold_bars:
                    raw_exit_px = bar_close
                    exit_reason = "time_stop"

            if raw_exit_px is not None and exit_reason is not None:
                if bar_vol <= 0:
                    pending_exit = True
                else:
                    sell_price = raw_exit_px * (1.0 - cfg.slip_rate) if apply_exit_slip else raw_exit_px
                    avail_base = qty + (dust if cfg.consolidate_dust else 0.0)
                    sell_qty = round_down_decimal(avail_base, rules.base_precision)
                    gross = sell_qty * sell_price
                    if sell_qty < rules.min_order_qty or gross < rules.min_order_amt:
                        pending_exit = True
                        blocked_exit_min_order += 1
                    else:
                        sell_fee = gross * cfg.fee_rate
                        proceeds_net = gross - sell_fee
                        free_cash += proceeds_net
                        if apply_exit_slip:
                            est_slip_usdt += sell_qty * raw_exit_px * cfg.slip_rate
                        fees_usdt += sell_fee
                        turnover_usdt += gross

                        rem_dust = max(0.0, avail_base - sell_qty)
                        # Индивидуальный PnL именно этой сделки без примеси переоценки прошлого dust
                        prior_dust_proceeds = entry_dust_before * sell_price * (1.0 - cfg.fee_rate)
                        # Оставшаяся от текущей сделки пыль оценивается как остаток базового актива (не свободный кэш)
                        trade_cash_pnl = proceeds_net - prior_dust_proceeds - entry_stake
                        trade_total_pnl = trade_cash_pnl + (rem_dust if cfg.consolidate_dust else (qty - sell_qty)) * sell_price * (1.0 - cfg.fee_rate)
                        if cfg.consolidate_dust:
                            dust = rem_dust
                        else:
                            dust += max(0.0, qty - sell_qty)

                        trade_pnls.append(trade_cash_pnl)
                        dur_h = float((i - entry_bar_idx + 1) * cfg.timeframe_minutes / 60.0)
                        trade_durations_h.append(dur_h)
                        exit_reason_counts[exit_reason] = exit_reason_counts.get(exit_reason, 0) + 1
                        bar_ts = pd.Timestamp(date_col.iat[i]) if (compute_windows or include_trades) else None
                        if compute_windows and bar_ts is not None:
                            closed_bars.append(bar_ts)
                        if include_trades and bar_ts is not None:
                            trades_log.append(
                                {
                                    "entry_utc": entry_ts.isoformat() if entry_ts else None,
                                    "exit_utc": bar_ts.isoformat(),
                                    "entry_price": round(entry_price, 6),
                                    "exit_price": round(sell_price, 6),
                                    "stake_usdt": round(entry_stake, 6),
                                    "sell_qty": sell_qty,
                                    "net_cash_pnl_usdt": round(trade_cash_pnl, 6),
                                    "net_with_dust_pnl_usdt": round(trade_total_pnl, 6),
                                    "duration_hours": round(dur_h, 2),
                                    "reason": exit_reason,
                                }
                            )

                        qty = 0.0
                        entry_price = 0.0
                        entry_stake = 0.0
                        entry_dust_before = 0.0
                        stop_price = None
                        target_price = None
                        pending_exit = False

        total_close = free_cash + (qty + dust) * bar_close
        total_low = free_cash + (qty + dust) * bar_low
        peak_equity = max(peak_equity, total_close)
        eq_close.append(total_close)
        eq_low.append(total_low)
        if compute_windows:
            active_flags.append(was_active)

    last_close = float(close_arr[-1])
    open_mark_usdt = qty * last_close
    dust_mark_usdt = dust * last_close
    final_mark_equity = free_cash + open_mark_usdt + dust_mark_usdt

    # Честный ликвидационный баланс в USDT на конец периода (с учётом minOrderAmt, комиссии и проскальзывания)
    liq_avail_base = qty + (dust if cfg.consolidate_dust else 0.0)
    liq_sell_qty = round_down_decimal(liq_avail_base, rules.base_precision)
    liq_sell_px = last_close * (1.0 - cfg.slip_rate)
    liq_gross = liq_sell_qty * liq_sell_px
    if liq_sell_qty >= rules.min_order_qty and liq_gross >= rules.min_order_amt:
        liquidation_cash_usdt = free_cash + liq_gross * (1.0 - cfg.fee_rate)
        end_sellable = True
    else:
        liquidation_cash_usdt = free_cash
        end_sellable = False

    wins = [p for p in trade_pnls if p > 0]
    losses = [p for p in trade_pnls if p <= 0]
    gross_wins = sum(wins)
    gross_losses = abs(sum(losses))
    profit_factor = (gross_wins / gross_losses) if gross_losses > 0 else (None if not gross_wins else float("inf"))
    if profit_factor == float("inf"):
        profit_factor_out: float | None = 999.0
    elif profit_factor is not None:
        profit_factor_out = round(profit_factor, 4)
    else:
        profit_factor_out = None

    win_stats = _compute_windows_and_drawdowns(
        initial_usdt=cfg.initial_usdt,
        dates_index=pd.DatetimeIndex(date_col.iloc[1:]) if compute_windows else None,
        eq_close=eq_close,
        eq_low=eq_low,
        closed_bars=closed_bars,
        active_flags=active_flags,
        start_ts=start_ts,
        end_ts=end_ts,
        compute_windows=compute_windows,
    )

    open_pnl_list = list(trade_pnls)
    if qty > 0.0:
        open_pnl_list.append(open_mark_usdt * (1.0 - cfg.fee_rate) - entry_stake)

    out: dict[str, Any] = {
        "strategy": spec.name,
        "family": spec.family,
        "pair": rules.pair,
        "sizing": cfg.sizing,
        "fee_rate": cfg.fee_rate,
        "slip_rate": cfg.slip_rate,
        "tp_mode": cfg.tp_mode,
        "consolidate_dust": cfg.consolidate_dust,
        "require_executable_stop": require_stop_guard,
        "initial_usdt": cfg.initial_usdt,
        "final_total_equity_mark_usdt": round(final_mark_equity, 6),
        "free_cash_usdt": round(free_cash, 6),
        "open_position_base": qty,
        "open_position_mark_usdt": round(open_mark_usdt, 6),
        "dust_base": dust,
        "dust_mark_usdt": round(dust_mark_usdt, 6),
        "liquidation_cash_usdt": round(liquidation_cash_usdt, 6),
        "end_position_sellable": end_sellable,
        "return_mark_pct": round((final_mark_equity / cfg.initial_usdt - 1.0) * 100.0, 4),
        "return_liquidation_pct": round((liquidation_cash_usdt / cfg.initial_usdt - 1.0) * 100.0, 4),
        "closed_trades": len(trade_pnls),
        "open_position_at_end": qty > 0.0,
        "pending_exit_at_end": pending_exit,
        "win_rate_pct": round(100.0 * len(wins) / len(trade_pnls), 2) if trade_pnls else None,
        "win_rate_including_open_pct": round(100.0 * sum(1 for p in open_pnl_list if p > 0) / len(open_pnl_list), 2) if open_pnl_list else None,
        "avg_win_usdt": round(float(np.mean(wins)), 6) if wins else None,
        "avg_loss_usdt": round(float(np.mean(losses)), 6) if losses else None,
        "profit_factor": profit_factor_out,
        "duration_hours_mean": round(float(np.mean(trade_durations_h)), 2) if trade_durations_h else None,
        "duration_hours_median": round(float(np.median(trade_durations_h)), 2) if trade_durations_h else None,
        "duration_hours_max": round(float(np.max(trade_durations_h)), 2) if trade_durations_h else None,
        "exposure_pct": round(100.0 * held_bars / len(eq_close), 2) if eq_close else 0.0,
        "turnover_usdt": round(turnover_usdt, 4),
        "fee_usdt": round(fees_usdt, 6),
        "est_slippage_usdt": round(est_slip_usdt, 6),
        "blocked_entry_min_order": blocked_entry_min_order,
        "blocked_entry_insufficient_cash": blocked_entry_insufficient_cash,
        "blocked_entry_unexecutable_stop": blocked_entry_unexecutable_stop,
        "blocked_entry_risk_limit": blocked_entry_risk_limit,
        "blocked_exit_min_order": blocked_exit_min_order,
        "ambiguous_candles": ambiguous_candles,
        "exit_reason_counts": exit_reason_counts,
        **win_stats,
    }
    if include_trades:
        out["trades"] = trades_log
    return out


def simulate_buy_and_hold(
    df: pd.DataFrame,
    *,
    rules: PairRules,
    cfg: SimConfig,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> dict[str, Any]:
    """Единообразная симуляция Buy-and-Hold по рыночной покупке на quoteCoin с Decimal-округлением."""
    sub = df[(df["date"] >= start_ts) & (df["date"] < end_ts)].sort_values("date").reset_index(drop=True)
    if sub.empty:
        raise ValueError("Пустой срез для Buy-and-Hold.")

    stake = round_down_decimal(cfg.initial_usdt, rules.quote_precision)
    buy_px = float(sub["open"].iloc[0]) * (1.0 + cfg.slip_rate)
    qty = (stake / buy_px) * (1.0 - cfg.fee_rate)
    free_cash = cfg.initial_usdt - stake
    entry_fee = stake * cfg.fee_rate
    entry_slip = stake * cfg.slip_rate

    closes = sub["close"].astype(float).to_numpy()
    lows = sub["low"].astype(float).to_numpy()
    dates = [pd.Timestamp(d) for d in sub["date"]]
    eq_close = (free_cash + qty * closes).tolist()
    eq_low = (free_cash + qty * lows).tolist()

    last_close = float(closes[-1])
    sell_px = last_close * (1.0 - cfg.slip_rate)
    sell_qty = round_down_decimal(qty, rules.base_precision)
    gross = sell_qty * sell_px
    sellable = sell_qty >= rules.min_order_qty and gross >= rules.min_order_amt
    if sellable:
        liq_cash = free_cash + gross * (1.0 - cfg.fee_rate)
        exit_fee = gross * cfg.fee_rate
        exit_slip = sell_qty * last_close * cfg.slip_rate
    else:
        liq_cash = free_cash
        exit_fee = 0.0
        exit_slip = 0.0

    final_mark = float(eq_close[-1])
    dates_index = pd.DatetimeIndex(sub["date"])
    win_stats = _compute_windows_and_drawdowns(
        initial_usdt=cfg.initial_usdt,
        dates_index=dates_index,
        eq_close=eq_close,
        eq_low=eq_low,
        closed_bars=[dates[-1]] if sellable else [],
        active_flags=[True] * len(dates),
        start_ts=start_ts,
        end_ts=end_ts,
    )
    return {
        "strategy": "buy_and_hold",
        "family": "benchmark",
        "pair": rules.pair,
        "fee_rate": cfg.fee_rate,
        "slip_rate": cfg.slip_rate,
        "initial_usdt": cfg.initial_usdt,
        "final_total_equity_mark_usdt": round(final_mark, 6),
        "free_cash_usdt": round(free_cash, 6),
        "open_position_base": qty,
        "open_position_mark_usdt": round(qty * last_close, 6),
        "liquidation_cash_usdt": round(liq_cash, 6),
        "end_position_sellable": sellable,
        "return_mark_pct": round((final_mark / cfg.initial_usdt - 1.0) * 100.0, 4),
        "return_liquidation_pct": round((liq_cash / cfg.initial_usdt - 1.0) * 100.0, 4),
        "exposure_pct": 100.0,
        "fee_usdt": round(entry_fee + exit_fee, 6),
        "est_slippage_usdt": round(entry_slip + exit_slip, 6),
        **win_stats,
    }


def _train_selection_score(res: dict[str, Any], *, min_train_trades: int = 5) -> float:
    """Консервативная оценка кандидата строго на train-окне (риск-скорректированная доходность)."""
    if int(res["closed_trades"]) < min_train_trades:
        return -1e9
    ret = float(res["return_liquidation_pct"])
    if ret <= 0.0:
        return ret - 100.0
    dd = max(1.0, float(res["max_drawdown_intrabar_low_pct"]))
    return ret / dd


def run_purged_walk_forward(
    df_with_signals: pd.DataFrame,
    *,
    rules: PairRules,
    candidates: list[StrategySpec] | tuple[StrategySpec, ...],
    cfg: SimConfig,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    train_bars: int,
    test_bars: int,
    step_bars: int,
    purge_bars: int,
    embargo_bars: int,
    min_train_trades: int = 5,
) -> dict[str, Any]:
    """Хронологический Purged Walk-Forward с вложенным отбором строго на train и OOS-оценкой."""
    sub = df_with_signals[
        (df_with_signals["date"] >= start_ts) & (df_with_signals["date"] < end_ts)
    ].sort_values("date").reset_index(drop=True)
    folds = generate_purged_walk_forward_folds(
        len(sub),
        train_size=train_bars,
        test_size=test_bars,
        step_size=step_bars,
        purge_candles=purge_bars,
        embargo_candles=embargo_bars,
    )
    if not folds:
        raise ValueError("Недостаточно данных для формирования хотя бы одного walk-forward фолда.")

    # Оцениваем (1) каждый фиксированный кандидат на OOS-фолдах и (2) вложенный отбор на train -> OOS test
    fixed_folds: dict[str, list[dict[str, Any]]] = {c.name: [] for c in candidates}
    nested_folds: list[dict[str, Any]] = []
    nested_capital = float(cfg.initial_usdt)
    base_pos = int(df_with_signals["date"].searchsorted(start_ts))

    for fold in folds:
        tr_start = pd.Timestamp(sub.loc[fold.train_start, "date"])
        tr_end = pd.Timestamp(sub.loc[fold.train_end - 1, "date"]) + pd.Timedelta(minutes=cfg.timeframe_minutes)
        te_start = pd.Timestamp(sub.loc[fold.test_start, "date"])
        te_end = pd.Timestamp(sub.loc[fold.test_end - 1, "date"]) + pd.Timedelta(minutes=cfg.timeframe_minutes)

        tr_slice = df_with_signals.iloc[max(0, base_pos + fold.train_start - 1) : base_pos + fold.train_end]
        te_slice = df_with_signals.iloc[max(0, base_pos + fold.test_start - 1) : base_pos + fold.test_end]

        best_spec: StrategySpec | None = None
        best_score = -1e9
        best_train_res: dict[str, Any] | None = None

        for spec in candidates:
            tr_res = simulate_strategy(tr_slice, rules=rules, spec=spec, cfg=cfg, start_ts=tr_start, end_ts=tr_end, compute_windows=False)
            sc = _train_selection_score(tr_res, min_train_trades=min_train_trades)
            if sc > best_score:
                best_score = sc
                best_spec = spec
                best_train_res = tr_res

            te_res = simulate_strategy(te_slice, rules=rules, spec=spec, cfg=cfg, start_ts=te_start, end_ts=te_end, compute_windows=False)
            fixed_folds[spec.name].append(
                {
                    "fold_id": fold.fold_id,
                    "test_start_utc": te_start.isoformat(),
                    "test_end_utc": te_end.isoformat(),
                    "return_liquidation_pct": te_res["return_liquidation_pct"],
                    "return_mark_pct": te_res["return_mark_pct"],
                    "max_drawdown_intrabar_low_pct": te_res["max_drawdown_intrabar_low_pct"],
                    "closed_trades": te_res["closed_trades"],
                    "fee_usdt": te_res["fee_usdt"],
                }
            )

        # Если ни один кандидат не положительный на train с достаточным числом сделок -> на OOS выбирается Cash
        if best_spec is None or best_score <= 0.0:
            nested_folds.append(
                {
                    "fold_id": fold.fold_id,
                    "train_start_utc": tr_start.isoformat(),
                    "train_end_utc": tr_end.isoformat(),
                    "test_start_utc": te_start.isoformat(),
                    "test_end_utc": te_end.isoformat(),
                    "selected_strategy": "cash",
                    "train_return_pct": 0.0,
                    "test_return_liquidation_pct": 0.0,
                    "test_max_dd_pct": 0.0,
                    "test_closed_trades": 0,
                    "chained_equity_usdt": round(nested_capital, 6),
                }
            )
        else:
            fold_cfg = SimConfig(
                initial_usdt=nested_capital,
                sizing=cfg.sizing,
                fee_rate=cfg.fee_rate,
                slip_rate=cfg.slip_rate,
                tp_mode=cfg.tp_mode,
                consolidate_dust=cfg.consolidate_dust,
                require_executable_stop=cfg.require_executable_stop,
                max_daily_loss_pct=cfg.max_daily_loss_pct,
                max_drawdown_pct=cfg.max_drawdown_pct,
                timeframe_minutes=cfg.timeframe_minutes,
            )
            te_res = simulate_strategy(te_slice, rules=rules, spec=best_spec, cfg=fold_cfg, start_ts=te_start, end_ts=te_end, compute_windows=False)
            nested_capital = float(te_res["liquidation_cash_usdt"])
            nested_folds.append(
                {
                    "fold_id": fold.fold_id,
                    "train_start_utc": tr_start.isoformat(),
                    "train_end_utc": tr_end.isoformat(),
                    "test_start_utc": te_start.isoformat(),
                    "test_end_utc": te_end.isoformat(),
                    "selected_strategy": best_spec.name,
                    "train_return_pct": best_train_res["return_liquidation_pct"] if best_train_res else 0.0,
                    "test_return_liquidation_pct": te_res["return_liquidation_pct"],
                    "test_max_dd_pct": te_res["max_drawdown_intrabar_low_pct"],
                    "test_closed_trades": te_res["closed_trades"],
                    "chained_equity_usdt": round(nested_capital, 6),
                }
            )

    fixed_summary: dict[str, Any] = {}
    for name, f_list in fixed_folds.items():
        rets = [f["return_liquidation_pct"] for f in f_list]
        active = [f for f in f_list if f["closed_trades"] > 0]
        compounded = 1.0
        for r in rets:
            compounded *= 1.0 + r / 100.0
        fixed_summary[name] = {
            "folds_count": len(f_list),
            "active_folds": len(active),
            "positive_active_folds": sum(1 for f in active if f["return_liquidation_pct"] > 0),
            "total_closed_trades": sum(f["closed_trades"] for f in f_list),
            "oos_compounded_return_pct": round((compounded - 1.0) * 100.0, 4),
            "mean_fold_return_pct": round(float(np.mean(rets)), 4),
            "worst_fold_dd_pct": round(max(f["max_drawdown_intrabar_low_pct"] for f in f_list), 4),
            "folds": f_list,
        }

    nested_active = [f for f in nested_folds if f["test_closed_trades"] > 0]
    return {
        "pair": rules.pair,
        "sizing": cfg.sizing,
        "fee_rate": cfg.fee_rate,
        "slip_rate": cfg.slip_rate,
        "folds_count": len(folds),
        "purge_bars": purge_bars,
        "embargo_bars": embargo_bars,
        "fixed_oos": fixed_summary,
        "nested_selection_oos": {
            "final_chained_equity_usdt": round(nested_capital, 6),
            "compounded_return_pct": round((nested_capital / cfg.initial_usdt - 1.0) * 100.0, 4),
            "active_folds": len(nested_active),
            "positive_active_folds": sum(1 for f in nested_active if f["test_return_liquidation_pct"] > 0),
            "total_closed_trades": sum(f["test_closed_trades"] for f in nested_folds),
            "worst_fold_dd_pct": round(max(f["test_max_dd_pct"] for f in nested_folds), 4),
            "folds": nested_folds,
        },
    }
