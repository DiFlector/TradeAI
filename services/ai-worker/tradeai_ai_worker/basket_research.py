from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

BASKET_PAIRS = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "XRP/USDT",
    "DOGE/USDT",
    "ADA/USDT",
    "LINK/USDT",
    "AVAX/USDT",
    "LTC/USDT",
    "SUI/USDT",
]


def simulate_spot_weights_portfolio(
    close_panel: pd.DataFrame,
    weights_panel: pd.DataFrame,
    *,
    fee_per_side: float = 0.001,
    slippage_per_side: float = 0.0,
) -> dict[str, Any]:
    """
    Строго каузальная портфельная симуляция spot-only (0 <= w_i, sum(w) <= 1.0):
    Веса weights_panel.iloc[t] определены по закрытию дня t и удерживаются на интервале t -> t+1.
    Комиссия и проскальзывание вычитаются с полного оборота sum(|w_t - w_{t-1}|).
    """
    w = weights_panel.reindex(close_panel.index).fillna(0.0).clip(lower=0.0)
    row_sums = w.sum(axis=1)
    scale = np.where(row_sums > 1.0, 1.0 / row_sums, 1.0)
    w = w.mul(scale, axis=0)

    next_ret = close_panel.pct_change().shift(-1).fillna(0.0)
    prev_w = w.shift(1).fillna(0.0)
    turnover = (w - prev_w).abs().sum(axis=1)

    cost_rate = fee_per_side + slippage_per_side
    # На последнем баре next_ret == 0, сделка не реализуется
    gross_ret = (w * next_ret).sum(axis=1)
    net_ret = gross_ret - turnover * cost_rate
    net_ret.iloc[-1] = 0.0

    equity = (1.0 + net_ret).cumprod()
    peak = equity.cummax()
    dd = ((peak - equity) / peak).max()

    total_ret = float(equity.iloc[-1] - 1.0) * 100.0
    max_dd = float(dd) * 100.0
    avg_exposure = float(w.sum(axis=1).mean()) * 100.0
    total_turnover = float(turnover.iloc[:-1].sum())
    rebalance_events = int((turnover.iloc[:-1] > 1e-6).sum())

    daily_std = float(net_ret.iloc[:-1].std())
    sharpe = (
        (float(net_ret.iloc[:-1].mean()) / daily_std) * np.sqrt(365.0)
        if daily_std > 1e-12
        else 0.0
    )

    return {
        "net_return_pct": round(total_ret, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "exposure_pct": round(avg_exposure, 1),
        "turnover": round(total_turnover, 2),
        "trades": rebalance_events,
    }


def build_donchian_weights(
    close_panel: pd.DataFrame,
    high_panel: pd.DataFrame,
    low_panel: pd.DataFrame,
    *,
    entry_window: int = 20,
    exit_window: int = 10,
) -> pd.DataFrame:
    """
    Классический Donchian Trend Breakout (spot-only, равный вес 1/N на каждый актив):
    - Вход: close[t] > max(high[t-entry_window .. t-1])
    - Выход: close[t] < min(low[t-exit_window .. t-1])
    """
    n_assets = close_panel.shape[1]
    upper = high_panel.shift(1).rolling(entry_window, min_periods=entry_window).max()
    lower = low_panel.shift(1).rolling(exit_window, min_periods=exit_window).min()

    weights = pd.DataFrame(0.0, index=close_panel.index, columns=close_panel.columns)
    for col in close_panel.columns:
        in_pos = False
        c = close_panel[col].to_numpy()
        u = upper[col].to_numpy()
        l = lower[col].to_numpy()
        out = np.zeros(len(c), dtype=float)
        for i in range(len(c)):
            if np.isnan(u[i]) or np.isnan(l[i]):
                continue
            if not in_pos and c[i] > u[i]:
                in_pos = True
            elif in_pos and c[i] < l[i]:
                in_pos = False
            if in_pos:
                out[i] = 1.0 / n_assets
        weights[col] = out
    return weights


def build_momentum_rotation_weights(
    close_panel: pd.DataFrame,
    *,
    lookback: int = 20,
    ema_filter: int = 50,
    top_k: int = 2,
    rebalance_every: int = 3,
) -> pd.DataFrame:
    """
    Кросс-секционная ротация по risk-adjusted импульсу (ret_20d / vol_20d) с абсолютным фильтром
    тренда (close > EMA50). Если подходит меньше top_k активов — остаток остаётся в USDT.
    """
    ret = close_panel.pct_change(lookback)
    vol = close_panel.pct_change().rolling(lookback, min_periods=lookback).std().replace(0.0, np.nan)
    score = ret / vol
    ema = close_panel.ewm(span=ema_filter, adjust=False).mean()
    above_ema = close_panel > ema

    weights = pd.DataFrame(0.0, index=close_panel.index, columns=close_panel.columns)
    current_w = pd.Series(0.0, index=close_panel.columns)

    for idx in range(len(close_panel)):
        if idx < max(lookback, ema_filter):
            continue
        if idx % rebalance_every == 0:
            s_row = score.iloc[idx]
            a_row = above_ema.iloc[idx]
            eligible = s_row[a_row & (s_row > 0) & s_row.notna()].sort_values(ascending=False)
            new_w = pd.Series(0.0, index=close_panel.columns)
            for pair in eligible.index[:top_k]:
                new_w[pair] = 1.0 / top_k
            current_w = new_w
        weights.iloc[idx] = current_w

    return weights
