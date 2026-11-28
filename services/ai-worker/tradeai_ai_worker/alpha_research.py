from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

ALPHA_FEATURE_COLUMNS = [
    "btc_ret_1",
    "btc_ret_6",
    "btc_ret_18",
    "btc_vol_18",
    "btc_atr_pct_14",
    "btc_rsi_14",
    "btc_dd_from_high_42",
    "eth_btc_ret_6",
    "eth_btc_ret_18",
    "btc_1d_ema20_ratio",
    "btc_1d_ema50_ratio",
    "regime_bull",
    "funding_rate",
    "funding_ma_9",
    "funding_z_30",
]


def prepare_funding_frame(funding_records: list[dict[str, Any]]) -> pd.DataFrame:
    """Преобразует публичные записи OKX funding-rate-history в отсортированный UTC DataFrame."""
    if not funding_records:
        return pd.DataFrame(columns=["available_ts", "funding_rate", "funding_ma_9", "funding_z_30"])

    rows = []
    for rec in funding_records:
        try:
            ts = pd.to_datetime(int(rec["fundingTime"]), unit="ms", utc=True)
            rate = float(rec["fundingRate"])
            rows.append({"available_ts": ts, "funding_rate": rate})
        except (KeyError, TypeError, ValueError):
            continue

    fdf = pd.DataFrame(rows).drop_duplicates(subset=["available_ts"]).sort_values("available_ts").reset_index(drop=True)
    fdf["available_ts"] = pd.to_datetime(fdf["available_ts"], utc=True).astype("datetime64[ns, UTC]")
    fdf["funding_ma_9"] = fdf["funding_rate"].rolling(window=9, min_periods=3).mean()
    std_30 = fdf["funding_rate"].rolling(window=30, min_periods=10).std().replace(0.0, np.nan)
    mean_30 = fdf["funding_rate"].rolling(window=30, min_periods=10).mean()
    fdf["funding_z_30"] = ((fdf["funding_rate"] - mean_30) / std_30).fillna(0.0)
    return fdf


def build_regime_and_cross_features(
    btc_4h: pd.DataFrame,
    eth_4h: pd.DataFrame,
    btc_1d: pd.DataFrame,
    funding_records: list[dict[str, Any]],
) -> pd.DataFrame:
    """
    Строит строго каузальные признаки на 4h сетке:
    - дневные индикаторы сдвинуты на +1d (доступны только ПОСЛЕ закрытия дневной свечи);
    - funding rate выровнен через merge_asof(..., direction='backward');
    - ETH/BTC выровнен по точным закрытым 4h свечам.
    """
    b = btc_4h.copy()
    b["date"] = pd.to_datetime(b["date"], utc=True).astype("datetime64[ns, UTC]")
    b = b.sort_values("date").reset_index(drop=True)

    close = b["close"].astype(float)
    high = b["high"].astype(float)
    low = b["low"].astype(float)

    log_ret_1 = np.log(close / close.shift(1))
    b["btc_ret_1"] = log_ret_1
    b["btc_ret_6"] = np.log(close / close.shift(6))
    b["btc_ret_18"] = np.log(close / close.shift(18))
    b["btc_vol_18"] = log_ret_1.rolling(window=18, min_periods=18).std()

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    b["btc_atr_pct_14"] = tr.rolling(window=14, min_periods=14).mean() / close.replace(0.0, np.nan)

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    b["btc_rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

    rolling_high = high.rolling(window=42, min_periods=42).max()
    b["btc_dd_from_high_42"] = (close / rolling_high) - 1.0

    # Кросс-признак ETH/BTC (строго по закрытым 4h свечам)
    e = eth_4h[["date", "close"]].copy()
    e["date"] = pd.to_datetime(e["date"], utc=True).astype("datetime64[ns, UTC]")
    e = e.rename(columns={"close": "eth_close"}).sort_values("date")
    b = pd.merge_asof(b, e, on="date", direction="backward")
    eth_btc = b["eth_close"].astype(float) / close.replace(0.0, np.nan)
    b["eth_btc_ret_6"] = np.log(eth_btc / eth_btc.shift(6))
    b["eth_btc_ret_18"] = np.log(eth_btc / eth_btc.shift(18))

    # Дневной фильтр режима (сдвиг на +1d: свеча 1d доступна только после закрытия!)
    d1 = btc_1d[["date", "close"]].copy()
    d1["date"] = pd.to_datetime(d1["date"], utc=True).astype("datetime64[ns, UTC]")
    d1 = d1.sort_values("date").reset_index(drop=True)
    d1_close = d1["close"].astype(float)
    ema20 = d1_close.ewm(span=20, adjust=False).mean()
    ema50 = d1_close.ewm(span=50, adjust=False).mean()
    d1["btc_1d_ema20_ratio"] = (d1_close / ema20) - 1.0
    d1["btc_1d_ema50_ratio"] = (d1_close / ema50) - 1.0
    d1["regime_bull"] = (d1_close > ema50).astype(float)
    d1["available_ts"] = (d1["date"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")

    b = pd.merge_asof(
        b,
        d1[["available_ts", "btc_1d_ema20_ratio", "btc_1d_ema50_ratio", "regime_bull"]],
        left_on="date",
        right_on="available_ts",
        direction="backward",
    ).drop(columns=["available_ts"])

    # Funding rate (каузальный backward merge_asof)
    fdf = prepare_funding_frame(funding_records)
    if not fdf.empty:
        b = pd.merge_asof(
            b,
            fdf[["available_ts", "funding_rate", "funding_ma_9", "funding_z_30"]],
            left_on="date",
            right_on="available_ts",
            direction="backward",
        ).drop(columns=["available_ts"])
    else:
        b["funding_rate"] = 0.0
        b["funding_ma_9"] = 0.0
        b["funding_z_30"] = 0.0

    return b


def build_triple_barrier_labels(
    df: pd.DataFrame,
    *,
    tp_pct: float = 0.03,
    sl_pct: float = 0.015,
    max_hold: int = 18,
    fee_per_side: float = 0.001,
) -> pd.DataFrame:
    """
    Triple-barrier labeling (только для обучения/оценки, никогда не подаётся в признаки):
    - Вход по close[t].
    - На свечах t+1 .. t+max_hold проверяется касание SL (консервативно имеет приоритет при
      одновременном касании на одной свече) и TP.
    - Возвращает y_tb (1/0), tb_return (с учётом 2*fee_per_side) и tb_hold_bars.
    """
    close = df["close"].astype(float).to_numpy()
    high = df["high"].astype(float).to_numpy()
    low = df["low"].astype(float).to_numpy()
    n = len(df)

    y_tb = np.full(n, np.nan)
    tb_ret = np.full(n, np.nan)
    tb_hold = np.full(n, np.nan)
    cost_rt = 2.0 * fee_per_side

    for i in range(n - max_hold):
        entry = close[i]
        tp_px = entry * (1.0 + tp_pct)
        sl_px = entry * (1.0 - sl_pct)
        hit = False
        for step in range(1, max_hold + 1):
            j = i + step
            # Консервативно: если на одной свече задеты и SL, и TP, считаем сработал SL
            if low[j] <= sl_px:
                y_tb[i] = 0.0
                tb_ret[i] = -sl_pct - cost_rt
                tb_hold[i] = step
                hit = True
                break
            if high[j] >= tp_px:
                y_tb[i] = 1.0
                tb_ret[i] = tp_pct - cost_rt
                tb_hold[i] = step
                hit = True
                break
        if not hit:
            r = (close[i + max_hold] / entry) - 1.0 - cost_rt
            y_tb[i] = 1.0 if r > 0.0 else 0.0
            tb_ret[i] = r
            tb_hold[i] = max_hold

    return pd.DataFrame({"y_tb": y_tb, "tb_ret": tb_ret, "tb_hold": tb_hold}, index=df.index)


def simulate_barrier_signals(
    signals: np.ndarray,
    tb_ret: np.ndarray,
    tb_hold: np.ndarray,
    *,
    extra_slippage_per_side: float = 0.0,
    stake_fraction: float = 0.25,
) -> dict[str, Any]:
    """Симулирует безперекрывающиеся сделки по булевым сигналам входа с учётом фактического удержания."""
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    rets: list[float] = []
    extra_rt = 2.0 * extra_slippage_per_side

    i = 0
    n = len(signals)
    while i < n:
        if bool(signals[i]) and np.isfinite(tb_ret[i]) and np.isfinite(tb_hold[i]):
            r = float(tb_ret[i]) - extra_rt
            rets.append(r)
            equity *= 1.0 + stake_fraction * r
            peak = max(peak, equity)
            max_dd = max(max_dd, (peak - equity) / peak)
            i += max(1, int(tb_hold[i]))
        else:
            i += 1

    wins = sum(1 for r in rets if r > 0)
    return {
        "trades": len(rets),
        "wins": wins,
        "win_rate_pct": round((wins / len(rets)) * 100.0, 2) if rets else 0.0,
        "net_return_pct": round((equity - 1.0) * 100.0, 4),
        "max_drawdown_pct": round(max_dd * 100.0, 4),
    }
