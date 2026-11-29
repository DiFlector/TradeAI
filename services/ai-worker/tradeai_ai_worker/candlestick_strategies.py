from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_context_filter(df: pd.DataFrame) -> pd.Series:
    """
    Контекстный фильтр (строго каузальный):
    повышенный объём (volume > 1.2 * MA20) И (тренд close > EMA50 ИЛИ перепроданность RSI14 < 38).
    """
    close = df["close"].astype(float)
    vol = df["volume"].astype(float)
    vol_ma = vol.rolling(20, min_periods=20).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    rsi14 = compute_rsi(close, 14)
    return (vol > 1.2 * vol_ma) & ((close > ema50) | (rsi14 < 38.0))


def _candle_parts(df: pd.DataFrame) -> tuple[pd.Series, ...]:
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    body = (c - o).abs()
    rng = (h - l).replace(0.0, np.nan)
    upper_wick = h - pd.concat([o, c], axis=1).max(axis=1)
    lower_wick = pd.concat([o, c], axis=1).min(axis=1) - l
    is_bull = c > o
    is_bear = c < o
    return o, h, l, c, body, rng, upper_wick, lower_wick, is_bull, is_bear


def pat_bullish_engulfing(df: pd.DataFrame) -> pd.Series:
    o, _, _, c, body, rng, _, _, is_bull, is_bear = _candle_parts(df)
    return (
        is_bear.shift(1, fill_value=False)
        & is_bull
        & (o <= c.shift(1))
        & (c >= o.shift(1))
        & (body > body.shift(1))
        & ((body / rng) > 0.45)
    )


def pat_hammer_pin_bar(df: pd.DataFrame) -> pd.Series:
    _, _, l, _, body, rng, upper_wick, lower_wick, is_bull, _ = _candle_parts(df)
    local_low = l <= l.shift(1).rolling(10, min_periods=10).min() * 1.003
    return (
        local_low
        & ((body / rng) <= 0.32)
        & (lower_wick >= 2.0 * body.clip(lower=1e-9))
        & ((lower_wick / rng) >= 0.55)
        & ((upper_wick / rng) <= 0.20)
        & is_bull
    )


def pat_morning_star(df: pd.DataFrame) -> pd.Series:
    o, _, _, c, body, rng, _, _, is_bull, is_bear = _candle_parts(df)
    mid1 = (o.shift(2) + c.shift(2)) / 2.0
    return (
        is_bear.shift(2, fill_value=False)
        & ((body.shift(2) / rng.shift(2)) > 0.5)
        & ((body.shift(1) / rng.shift(1)) < 0.35)
        & is_bull
        & (c > mid1)
        & ((body / rng) > 0.45)
    )


def pat_inside_bar_breakout(df: pd.DataFrame) -> pd.Series:
    _, h, l, c, _, _, _, _, is_bull, _ = _candle_parts(df)
    inside_prev = (h.shift(1) <= h.shift(2)) & (l.shift(1) >= l.shift(2))
    return inside_prev & is_bull & (c > h.shift(2))


def pat_three_white_soldiers(df: pd.DataFrame) -> pd.Series:
    _, _, _, c, body, rng, upper_wick, _, is_bull, _ = _candle_parts(df)
    strong_bull = is_bull & ((body / rng) > 0.55) & ((upper_wick / rng) < 0.20)
    return (
        strong_bull
        & strong_bull.shift(1, fill_value=False)
        & strong_bull.shift(2, fill_value=False)
        & (c > c.shift(1))
        & (c.shift(1) > c.shift(2))
    )


def pat_bullish_harami(df: pd.DataFrame) -> pd.Series:
    o, _, _, c, body, rng, _, _, is_bull, is_bear = _candle_parts(df)
    return (
        is_bear.shift(1, fill_value=False)
        & ((body.shift(1) / rng.shift(1)) > 0.55)
        & is_bull
        & (o >= c.shift(1))
        & (c <= o.shift(1))
        & (body < 0.5 * body.shift(1))
    )


def pat_piercing_line(df: pd.DataFrame) -> pd.Series:
    o, _, _, c, body, rng, _, _, is_bull, is_bear = _candle_parts(df)
    mid1 = (o.shift(1) + c.shift(1)) / 2.0
    return (
        is_bear.shift(1, fill_value=False)
        & ((body.shift(1) / rng.shift(1)) > 0.50)
        & is_bull
        & (o <= c.shift(1) * 1.001)
        & (c > mid1)
        & (c < o.shift(1))
    )


def pat_bullish_marubozu(df: pd.DataFrame) -> pd.Series:
    _, _, _, _, body, rng, upper_wick, lower_wick, is_bull, _ = _candle_parts(df)
    vol = df["volume"].astype(float)
    vol_ma = vol.rolling(20, min_periods=20).mean()
    return (
        is_bull
        & ((body / rng) >= 0.78)
        & ((upper_wick / rng) <= 0.12)
        & ((lower_wick / rng) <= 0.12)
        & (vol > 1.3 * vol_ma)
    )


def pat_tweezer_bottom(df: pd.DataFrame) -> pd.Series:
    _, _, l, _, _, _, _, _, is_bull, is_bear = _candle_parts(df)
    same_low = ((l - l.shift(1)).abs() / l.shift(1).replace(0.0, np.nan)) <= 0.002
    local_low = l <= l.shift(1).rolling(10, min_periods=10).min() * 1.003
    return is_bear.shift(1, fill_value=False) & is_bull & same_low & local_low


def pat_dragonfly_doji(df: pd.DataFrame) -> pd.Series:
    _, _, l, _, body, rng, upper_wick, lower_wick, _, _ = _candle_parts(df)
    local_low = l <= l.shift(1).rolling(10, min_periods=10).min() * 1.003
    return (
        local_low
        & ((body / rng) <= 0.15)
        & ((lower_wick / rng) >= 0.65)
        & ((upper_wick / rng) <= 0.15)
    )


def pat_outside_bar_bullish(df: pd.DataFrame) -> pd.Series:
    _, h, l, c, _, _, _, _, is_bull, _ = _candle_parts(df)
    return is_bull & (l < l.shift(1)) & (h > h.shift(1)) & (c > h.shift(1))


def pat_liquidity_sweep_pin(df: pd.DataFrame) -> pd.Series:
    _, _, l, c, _, _, _, _, is_bull, _ = _candle_parts(df)
    prev_low_20 = l.shift(1).rolling(20, min_periods=20).min()
    vol = df["volume"].astype(float)
    vol_ma = vol.rolling(20, min_periods=20).mean()
    return is_bull & (l < prev_low_20) & (c > prev_low_20) & (vol > 1.3 * vol_ma)


CANDLESTICK_PATTERNS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "Bullish Engulfing": pat_bullish_engulfing,
    "Hammer / Pin Bar": pat_hammer_pin_bar,
    "Morning Star": pat_morning_star,
    "Inside Bar Breakout": pat_inside_bar_breakout,
    "Three White Soldiers": pat_three_white_soldiers,
    "Bullish Harami": pat_bullish_harami,
    "Piercing Line": pat_piercing_line,
    "Bullish Marubozu": pat_bullish_marubozu,
    "Tweezer Bottom": pat_tweezer_bottom,
    "Dragonfly Doji": pat_dragonfly_doji,
    "Outside Bar Bullish": pat_outside_bar_bullish,
    "Liquidity Sweep Pin": pat_liquidity_sweep_pin,
}


def simulate_atr_barrier_trades(
    df: pd.DataFrame,
    signals: pd.Series,
    *,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 2.5,
    max_hold: int = 24,
    fee_per_side: float = 0.001,
    slippage_per_side: float = 0.0,
) -> list[float]:
    """
    Строго каузальная симуляция сделок по булевым сигналам на одном активе:
    - Вход по close[t].
    - Выход по SL = entry - sl_atr_mult * ATR14[t] (консервативный приоритет на одной свече),
      TP = entry + tp_atr_mult * ATR14[t], или по close[t + max_hold].
    - Возвращает список чистых доходностей сделок (после 2 * (fee + slippage)).
    """
    atr = compute_atr(df, 14).to_numpy()
    close = df["close"].astype(float).to_numpy()
    high = df["high"].astype(float).to_numpy()
    low = df["low"].astype(float).to_numpy()
    sig = signals.fillna(False).to_numpy(dtype=bool)
    cost_rt = 2.0 * (fee_per_side + slippage_per_side)

    rets: list[float] = []
    i = 0
    n = len(df)
    while i < n - 1:
        if sig[i] and np.isfinite(atr[i]) and atr[i] > 0:
            entry = close[i]
            sl_px = entry - sl_atr_mult * atr[i]
            tp_px = entry + tp_atr_mult * atr[i]
            end_j = min(n - 1, i + max_hold)
            exit_j = end_j
            trade_ret = (close[end_j] / entry) - 1.0 - cost_rt

            for j in range(i + 1, end_j + 1):
                if low[j] <= sl_px:
                    trade_ret = (sl_px / entry) - 1.0 - cost_rt
                    exit_j = j
                    break
                if high[j] >= tp_px:
                    trade_ret = (tp_px / entry) - 1.0 - cost_rt
                    exit_j = j
                    break

            rets.append(float(trade_ret))
            i = exit_j + 1
        else:
            i += 1
    return rets


def summarize_trade_returns(trade_returns: list[float], *, stake_fraction: float = 0.10) -> dict[str, Any]:
    if not trade_returns:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "avg_trade_pct": 0.0,
            "profit_factor": 0.0,
            "net_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
        }
    arr = np.array(trade_returns, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
    pf = gross_win / gross_loss if gross_loss > 1e-12 else (99.0 if gross_win > 0 else 0.0)

    equity = np.cumprod(1.0 + stake_fraction * arr)
    peaks = np.maximum.accumulate(equity)
    dd = float(abs(((equity / peaks) - 1.0).min())) * 100.0
    return {
        "trades": len(arr),
        "win_rate_pct": round((len(wins) / len(arr)) * 100.0, 1),
        "avg_trade_pct": round(float(arr.mean()) * 100.0, 3),
        "profit_factor": round(pf, 2),
        "net_return_pct": round((float(equity[-1]) - 1.0) * 100.0, 2),
        "max_drawdown_pct": round(dd, 2),
    }
