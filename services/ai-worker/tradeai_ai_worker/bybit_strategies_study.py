from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PAIRS_10 = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT",
    "ADA/USDT", "LINK/USDT", "AVAX/USDT", "LTC/USDT", "SUI/USDT",
]

PAIRS_20 = PAIRS_10 + [
    "NEAR/USDT", "TRX/USDT", "OP/USDT", "UNI/USDT", "BNB/USDT",
    "DOT/USDT", "FIL/USDT", "BCH/USDT", "XLM/USDT", "ICP/USDT",
]

DEV_START = pd.Timestamp("2023-07-01T00:00:00Z")
DEV_END = pd.Timestamp("2025-12-31T23:59:59Z")
HOLD_START = pd.Timestamp("2026-01-01T00:00:00Z")
HOLD_END = pd.Timestamp("2026-11-29T00:00:00Z")


def load_feather(data_dir: Path, pair: str, tf: str) -> pd.DataFrame:
    fname = f"{pair.replace('/', '_')}-{tf}.feather"
    path = data_dir / fname
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")
    df = pd.read_feather(path)
    df["date"] = pd.to_datetime(df["date"], utc=True).astype("datetime64[ns, UTC]")
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return df


def compute_common_indicators(df: pd.DataFrame) -> pd.DataFrame:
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
    out["ema50"] = c.ewm(span=50, adjust=False).mean()
    out["ema20"] = c.ewm(span=20, adjust=False).mean()
    out["vol_ma20"] = v.rolling(20, min_periods=20).mean()
    out["vol_ratio"] = v / out["vol_ma20"].replace(0.0, np.nan)

    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi14"] = 100.0 - (100.0 / (1.0 + rs))

    bb_mid = c.rolling(20, min_periods=20).mean()
    bb_std = c.rolling(20, min_periods=20).std(ddof=0)
    out["bb_mid"] = bb_mid
    out["bb_lower"] = bb_mid - 2.0 * bb_std
    out["bb_z"] = (c - bb_mid) / bb_std.replace(0.0, np.nan)

    # Donchian strictly causal (prior candles only)
    out["donch_high40"] = h.shift(1).rolling(40, min_periods=40).max()
    out["donch_low20"] = l.shift(1).rolling(20, min_periods=20).min()

    # Liquidity Sweep (strictly causal: prior 20 candles low)
    prev_low20 = l.shift(1).rolling(20, min_periods=20).min()
    candle_rng = (h - l).replace(0.0, np.nan)
    lower_wick = (np.minimum(o, c) - l) / candle_rng
    out["lower_wick_ratio"] = lower_wick.fillna(0.0)
    out["dist_ema50_pct"] = (c - out["ema50"]) / out["ema50"].replace(0.0, np.nan)
    out["ret_3"] = c.pct_change(3)
    out["ret_12"] = c.pct_change(12)

    sweep_raw = (l < prev_low20) & (c > prev_low20) & (lower_wick >= 0.40) & (c > o)
    out["sweep_ctx"] = (sweep_raw & (out["vol_ratio"] >= 1.1) & (out["rsi14"] < 48.0)).astype(int)

    # Mean-reversion oversold bounce (strictly causal)
    mr_raw = (
        (out["rsi14"] < 28.0)
        & (c < out["bb_lower"])
        & ((c - l) / candle_rng >= 0.35)
        & (out["atr_pct"] > 0.003)
    )
    out["mr_1h_sig"] = mr_raw.astype(int)

    mr4h_raw = (
        (out["rsi14"] < 30.0)
        & (c < out["bb_lower"])
        & ((c - l) / candle_rng >= 0.30)
        & (out["atr_pct"] > 0.005)
    )
    out["mr_4h_sig"] = mr4h_raw.astype(int)

    # Donchian breakout (strictly causal)
    out["donch_sig"] = ((c > out["donch_high40"]) & (out["vol_ratio"] >= 1.1)).astype(int)
    return out


def attach_btc_1d_regime(df: pd.DataFrame, btc_1d: pd.DataFrame) -> pd.DataFrame:
    b = btc_1d[["date", "close"]].copy()
    b["ema200"] = b["close"].astype(float).ewm(span=200, adjust=False).mean()
    # Strictly causal: 1d candle closing at D 00:00 UTC is available only on next day D+1 00:00 UTC
    b["avail_date"] = (b["date"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")
    b["btc_1d_bull_200"] = (b["close"].astype(float) > b["ema200"]).astype(int)
    b["btc_1d_dist200"] = (b["close"].astype(float) - b["ema200"]) / b["ema200"].replace(0.0, np.nan)
    merged = pd.merge_asof(
        df.sort_values("date"),
        b[["avail_date", "btc_1d_bull_200", "btc_1d_dist200"]].sort_values("avail_date"),
        left_on="date",
        right_on="avail_date",
        direction="backward",
    )
    merged["btc_1d_bull_200"] = merged["btc_1d_bull_200"].fillna(1).astype(int)
    merged["btc_1d_dist200"] = merged["btc_1d_dist200"].fillna(0.0)
    return merged


def add_cross_breadth(dfs: dict[str, pd.DataFrame], sig_col: str, out_col: str) -> None:
    sig_frames = []
    for pair, df in dfs.items():
        s = df.set_index("date")[sig_col].rename(pair)
        sig_frames.append(s)
    mat = pd.concat(sig_frames, axis=1).fillna(0).astype(int)
    breadth = mat.sum(axis=1).rename(out_col)
    for pair, df in dfs.items():
        df[out_col] = df["date"].map(breadth).fillna(0).astype(int)


@dataclass
class Trade:
    pair: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    stake: float
    net_pnl: float
    net_ret: float
    exit_reason: str
    features: dict[str, float]


def simulate_strategy(
    dfs: dict[str, pd.DataFrame],
    *,
    sig_col: str,
    breadth_col: str | None,
    min_breadth_bull: int,
    min_breadth_bear: int,
    require_btc_bull: bool = False,
    tp_atr_mult: float = 3.0,
    sl_atr_mult: float = 1.5,
    time_stop_hours: float = 96.0,
    stake_amount: float = 100.0,
    max_open_trades: int = 10,
    initial_wallet: float = 1000.0,
    fee: float = 0.001,
    start_ts: pd.Timestamp = DEV_START,
    end_ts: pd.Timestamp = HOLD_END,
    ml_probs: dict[tuple[str, pd.Timestamp], float] | None = None,
    ml_threshold: float = 0.50,
) -> tuple[list[Trade], pd.Series]:
    # Build unified timeline & fast dict lookup (100x faster than pandas .loc in loop)
    all_dates_set: set[pd.Timestamp] = set()
    fast_data: dict[str, dict[pd.Timestamp, tuple[Any, ...]]] = {}
    for p, df in dfs.items():
        sub = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)]
        dates = sub["date"].tolist()
        all_dates_set.update(dates)
        highs = sub["high"].to_numpy(dtype=float)
        lows = sub["low"].to_numpy(dtype=float)
        closes = sub["close"].to_numpy(dtype=float)
        sigs = sub[sig_col].to_numpy(dtype=int)
        btc_bulls = sub["btc_1d_bull_200"].to_numpy(dtype=int)
        breadths = sub[breadth_col].to_numpy(dtype=int) if breadth_col else np.ones(len(sub), dtype=int)
        atrs = sub["atr14"].to_numpy(dtype=float)
        atr_pcts = sub["atr_pct"].to_numpy(dtype=float)
        rsis = sub["rsi14"].to_numpy(dtype=float)
        vol_rs = sub["vol_ratio"].to_numpy(dtype=float)
        bb_zs = sub["bb_z"].to_numpy(dtype=float)
        lws = sub["lower_wick_ratio"].to_numpy(dtype=float)
        d_emas = sub["dist_ema50_pct"].to_numpy(dtype=float)
        r3s = sub["ret_3"].to_numpy(dtype=float)
        r12s = sub["ret_12"].to_numpy(dtype=float)
        b_dists = sub["btc_1d_dist200"].to_numpy(dtype=float)
        fast_data[p] = {
            dates[i]: (
                highs[i], lows[i], closes[i], sigs[i], btc_bulls[i], breadths[i],
                atrs[i], atr_pcts[i], rsis[i], vol_rs[i], bb_zs[i], lws[i],
                d_emas[i], r3s[i], r12s[i], b_dists[i],
            )
            for i in range(len(dates))
        }
    all_dates = sorted(all_dates_set)
    pair_list = list(dfs.keys())

    cash = float(initial_wallet)
    open_pos: dict[str, dict[str, Any]] = {}
    trades: list[Trade] = []
    equity_points: list[tuple[pd.Timestamp, float]] = []

    for ts in all_dates:
        # 1. Check exits on currently open positions (conservative: SL checked before TP)
        to_close: list[str] = []
        for pair, pos in open_pos.items():
            row = fast_data[pair].get(ts)
            if row is None:
                continue
            high, low, close = row[0], row[1], row[2]
            age_h = (ts - pos["entry_time"]).total_seconds() / 3600.0

            exit_price: float | None = None
            reason = ""
            if low <= pos["sl_price"]:
                exit_price = pos["sl_price"]
                reason = "sl"
            elif high >= pos["tp_price"]:
                exit_price = pos["tp_price"]
                reason = "tp"
            elif age_h >= time_stop_hours:
                exit_price = close
                reason = "time_stop"

            if exit_price is not None:
                gross_val = pos["qty"] * exit_price
                net_val = gross_val * (1.0 - fee)
                net_pnl = net_val - pos["stake"]
                net_ret = net_pnl / pos["stake"]
                cash += net_val
                trades.append(
                    Trade(
                        pair=pair,
                        entry_time=pos["entry_time"],
                        exit_time=ts,
                        entry_price=pos["entry_price"],
                        exit_price=exit_price,
                        stake=pos["stake"],
                        net_pnl=net_pnl,
                        net_ret=net_ret,
                        exit_reason=reason,
                        features=pos["features"],
                    )
                )
                to_close.append(pair)

        for p in to_close:
            del open_pos[p]

        # 2. Check new entries on closed candle `ts` (enter at close[ts] with fee)
        if len(open_pos) < max_open_trades and cash >= stake_amount:
            for pair in pair_list:
                if pair in open_pos or len(open_pos) >= max_open_trades or cash < stake_amount:
                    continue
                row = fast_data[pair].get(ts)
                if row is None or row[3] != 1:
                    continue
                btc_bull = row[4]
                if require_btc_bull and btc_bull != 1:
                    continue
                if breadth_col is not None:
                    req = min_breadth_bull if btc_bull == 1 else min_breadth_bear
                    if row[5] < req:
                        continue
                close = row[2]
                atr = row[6]
                if not math.isfinite(atr) or atr <= 0.0 or close <= 0.0:
                    continue

                if ml_probs is not None:
                    prob = ml_probs.get((pair, ts))
                    if prob is None or prob < ml_threshold:
                        continue

                entry_price = close
                net_in = stake_amount * (1.0 - fee)
                qty = net_in / entry_price
                cash -= stake_amount
                feats = {
                    "atr_pct": row[7] if math.isfinite(row[7]) else 0.0,
                    "rsi14": row[8] if math.isfinite(row[8]) else 50.0,
                    "vol_ratio": row[9] if math.isfinite(row[9]) else 1.0,
                    "bb_z": row[10] if math.isfinite(row[10]) else 0.0,
                    "lower_wick_ratio": row[11],
                    "dist_ema50_pct": row[12] if math.isfinite(row[12]) else 0.0,
                    "ret_3": row[13] if math.isfinite(row[13]) else 0.0,
                    "ret_12": row[14] if math.isfinite(row[14]) else 0.0,
                    "btc_1d_bull_200": float(btc_bull),
                    "btc_1d_dist200": row[15],
                    "breadth": float(row[5]),
                }
                open_pos[pair] = {
                    "entry_time": ts,
                    "entry_price": entry_price,
                    "qty": qty,
                    "stake": stake_amount,
                    "sl_price": entry_price - sl_atr_mult * atr,
                    "tp_price": entry_price + tp_atr_mult * atr,
                    "features": feats,
                }

        # Mark-to-market equity
        mtm = cash
        for pair, pos in open_pos.items():
            row = fast_data[pair].get(ts)
            if row is not None:
                mtm += pos["qty"] * row[2] * (1.0 - fee)
            else:
                mtm += pos["stake"]
        equity_points.append((ts, mtm))

    eq = pd.Series({t: v for t, v in equity_points}).sort_index()
    daily_eq = eq.resample("1D").last().ffill()
    return trades, daily_eq


def compute_metrics(trades: list[Trade], daily_eq: pd.Series, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> dict[str, Any]:
    eq = daily_eq[(daily_eq.index >= start_ts) & (daily_eq.index <= end_ts)]
    if eq.empty:
        return {"trades": 0, "trades_per_day": 0.0, "ret_pct": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0, "pf": 0.0, "win_rate": 0.0}
    tr = [t for t in trades if start_ts <= t.exit_time <= end_ts]
    ret_pct = (eq.iloc[-1] / eq.iloc[0] - 1.0) * 100.0
    roll_max = eq.cummax()
    dd = (eq / roll_max - 1.0) * 100.0
    max_dd = abs(float(dd.min()))
    daily_rets = eq.pct_change().dropna()
    sharpe = float((daily_rets.mean() / daily_rets.std()) * math.sqrt(365.0)) if daily_rets.std() > 0 else 0.0

    wins = [t.net_pnl for t in tr if t.net_pnl > 0]
    losses = [abs(t.net_pnl) for t in tr if t.net_pnl <= 0]
    pf = (sum(wins) / sum(losses)) if sum(losses) > 0 else (99.0 if wins else 0.0)
    win_rate = (len(wins) / len(tr) * 100.0) if tr else 0.0
    days = max(1, (end_ts - start_ts).days)
    return {
        "trades": len(tr),
        "trades_per_day": round(len(tr) / days, 2),
        "ret_pct": round(float(ret_pct), 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "pf": round(float(pf), 2),
        "win_rate": round(win_rate, 1),
    }


def build_purged_wf_ml_probs(
    all_trades: list[Trade],
    *,
    purge_hours: float = 96.0,
    min_train: int = 80,
) -> dict[tuple[str, pd.Timestamp], float]:
    """Хронологический Purged Walk-Forward LightGBM: для каждого месяца обучается строго на прошлых сделках с purge."""
    from lightgbm import LGBMClassifier

    if len(all_trades) < min_train:
        return {}
    rows = []
    for t in all_trades:
        r = dict(t.features)
        r["pair"] = t.pair
        r["entry_time"] = t.entry_time
        r["exit_time"] = t.exit_time
        r["y"] = 1 if t.net_pnl > 0 else 0
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("entry_time").reset_index(drop=True)
    feat_cols = [c for c in df.columns if c not in ("pair", "entry_time", "exit_time", "y")]

    df["ym"] = df["entry_time"].dt.to_period("M")
    probs: dict[tuple[str, pd.Timestamp], float] = {}
    months = sorted(df["ym"].unique())
    purge_td = pd.Timedelta(hours=purge_hours)

    for m in months:
        test_mask = df["ym"] == m
        test_df = df[test_mask]
        if test_df.empty:
            continue
        cutoff = test_df["entry_time"].min() - purge_td
        train_df = df[df["exit_time"] <= cutoff]
        if len(train_df) < min_train or train_df["y"].nunique() < 2:
            continue
        clf = LGBMClassifier(
            n_estimators=80,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.05,
            min_child_samples=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
        clf.fit(train_df[feat_cols], train_df["y"])
        preds = clf.predict_proba(test_df[feat_cols])[:, 1]
        for idx, p in zip(test_df.index, preds):
            probs[(df.loc[idx, "pair"], df.loc[idx, "entry_time"])] = float(p)
    return probs


def combine_portfolios(
    components: list[tuple[str, float, pd.Series, list[Trade]]],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> dict[str, Any]:
    eq_norm_list = []
    daily_rets_map: dict[str, pd.Series] = {}
    total_trades = 0
    for name, w, eq, tr in components:
        sub = eq[(eq.index >= start_ts) & (eq.index <= end_ts)]
        norm = sub / sub.iloc[0]
        eq_norm_list.append(w * norm)
        daily_rets_map[name] = norm.pct_change().dropna()
        total_trades += len([t for t in tr if start_ts <= t.exit_time <= end_ts])
    comb_eq = sum(eq_norm_list) * 1000.0
    ret_pct = (comb_eq.iloc[-1] / comb_eq.iloc[0] - 1.0) * 100.0
    max_dd = abs(float(((comb_eq / comb_eq.cummax()) - 1.0).min() * 100.0))
    dr = comb_eq.pct_change().dropna()
    sharpe = float((dr.mean() / dr.std()) * math.sqrt(365.0)) if dr.std() > 0 else 0.0
    days = max(1, (end_ts - start_ts).days)
    corr_df = pd.DataFrame(daily_rets_map).corr()
    mean_corr = float(corr_df.values[np.triu_indices_from(corr_df.values, k=1)].mean()) if len(components) > 1 else 1.0
    return {
        "trades": total_trades,
        "trades_per_day": round(total_trades / days, 2),
        "ret_pct": round(float(ret_pct), 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "mean_corr": round(mean_corr, 3),
    }


def main() -> None:
    data_dir = Path("/freqtrade/user_data/data/bybit")
    btc_1d = load_feather(data_dir, "BTC/USDT", "1d")

    # Load 4h (20 pairs) and 1h (10 pairs)
    dfs_4h_20: dict[str, pd.DataFrame] = {}
    for p in PAIRS_20:
        df = compute_common_indicators(load_feather(data_dir, p, "4h"))
        dfs_4h_20[p] = attach_btc_1d_regime(df, btc_1d)

    dfs_4h_10 = {p: dfs_4h_20[p].copy() for p in PAIRS_10}
    add_cross_breadth(dfs_4h_10, "sweep_ctx", "sweep_breadth")
    add_cross_breadth(dfs_4h_10, "mr_4h_sig", "mr_breadth")
    add_cross_breadth(dfs_4h_20, "sweep_ctx", "sweep_breadth")

    dfs_1h_10: dict[str, pd.DataFrame] = {}
    for p in PAIRS_10:
        df = compute_common_indicators(load_feather(data_dir, p, "1h"))
        dfs_1h_10[p] = attach_btc_1d_regime(df, btc_1d)
    add_cross_breadth(dfs_1h_10, "sweep_ctx", "sweep_breadth")
    add_cross_breadth(dfs_1h_10, "mr_1h_sig", "mr_breadth")

    # Benchmarks (BTC B&H and Basket10 B&H)
    btc_4h = dfs_4h_10["BTC/USDT"].set_index("date")["close"].resample("1D").last().ffill()
    b10_close = pd.concat(
        [dfs_4h_10[p].set_index("date")["close"].resample("1D").last().ffill().rename(p) for p in PAIRS_10],
        axis=1,
    ).ffill()

    def bh_metrics(series: pd.Series, s: pd.Timestamp, e: pd.Timestamp) -> dict[str, Any]:
        sub = series[(series.index >= s) & (series.index <= e)]
        ret = (sub.iloc[-1] / sub.iloc[0] - 1.0) * 100.0
        dd = abs(float(((sub / sub.cummax()) - 1.0).min() * 100.0))
        dr = sub.pct_change().dropna()
        sh = float((dr.mean() / dr.std()) * math.sqrt(365.0)) if dr.std() > 0 else 0.0
        return {"ret_pct": round(float(ret), 2), "max_dd_pct": round(dd, 2), "sharpe": round(sh, 2)}

    b10_dev = (b10_close.loc[DEV_START:DEV_END] / b10_close.loc[DEV_START:DEV_END].iloc[0]).mean(axis=1)
    b10_hold = (b10_close.loc[HOLD_START:HOLD_END] / b10_close.loc[HOLD_START:HOLD_END].iloc[0]).mean(axis=1)

    results: dict[str, Any] = {
        "benchmarks": {
            "BTC_BH": {"dev": bh_metrics(btc_4h, DEV_START, DEV_END), "holdout": bh_metrics(btc_4h, HOLD_START, HOLD_END)},
            "Basket10_BH": {"dev": bh_metrics(b10_dev, DEV_START, DEV_END), "holdout": bh_metrics(b10_hold, HOLD_START, HOLD_END)},
        },
        "strategies": {},
        "combos": {},
    }

    configs = {
        "S1_Sweep4h_10p": dict(dfs=dfs_4h_10, sig_col="sweep_ctx", breadth_col="sweep_breadth", min_breadth_bull=2, min_breadth_bear=3, tp_atr_mult=3.0, sl_atr_mult=1.5, time_stop_hours=96.0, stake_amount=100.0, max_open_trades=10),
        "S2_Sweep4h_20p": dict(dfs=dfs_4h_20, sig_col="sweep_ctx", breadth_col="sweep_breadth", min_breadth_bull=3, min_breadth_bear=4, tp_atr_mult=3.0, sl_atr_mult=1.5, time_stop_hours=96.0, stake_amount=50.0, max_open_trades=20),
        "S3_Sweep1h_10p": dict(dfs=dfs_1h_10, sig_col="sweep_ctx", breadth_col="sweep_breadth", min_breadth_bull=2, min_breadth_bear=3, tp_atr_mult=3.0, sl_atr_mult=1.5, time_stop_hours=36.0, stake_amount=100.0, max_open_trades=10),
        "S4_MeanRev1h_10p": dict(dfs=dfs_1h_10, sig_col="mr_1h_sig", breadth_col="mr_breadth", min_breadth_bull=2, min_breadth_bear=3, tp_atr_mult=2.2, sl_atr_mult=1.5, time_stop_hours=24.0, stake_amount=100.0, max_open_trades=10),
        "S5_MeanRev4h_10p": dict(dfs=dfs_4h_10, sig_col="mr_4h_sig", breadth_col="mr_breadth", min_breadth_bull=2, min_breadth_bear=3, tp_atr_mult=2.5, sl_atr_mult=1.5, time_stop_hours=72.0, stake_amount=100.0, max_open_trades=10),
        "S6_Donchian4h_10p": dict(dfs=dfs_4h_10, sig_col="donch_sig", breadth_col=None, min_breadth_bull=1, min_breadth_bear=1, require_btc_bull=True, tp_atr_mult=4.0, sl_atr_mult=2.0, time_stop_hours=120.0, stake_amount=100.0, max_open_trades=10),
    }

    base_runs: dict[str, tuple[list[Trade], pd.Series]] = {}
    stress_runs: dict[str, tuple[list[Trade], pd.Series]] = {}

    for name, kw in configs.items():
        tr_b, eq_b = simulate_strategy(**kw, fee=0.001)
        tr_s, eq_s = simulate_strategy(**kw, fee=0.0025)
        base_runs[name] = (tr_b, eq_b)
        stress_runs[name] = (tr_s, eq_s)
        results["strategies"][name] = {
            "dev_base": compute_metrics(tr_b, eq_b, DEV_START, DEV_END),
            "dev_stress": compute_metrics(tr_s, eq_s, DEV_START, DEV_END),
            "hold_base": compute_metrics(tr_b, eq_b, HOLD_START, HOLD_END),
            "hold_stress": compute_metrics(tr_s, eq_s, HOLD_START, HOLD_END),
        }

    # Purged Walk-Forward LightGBM meta-filter on S2 (20p 4h) and S4 (1h MR)
    for ml_target, purge_h in [("S2_Sweep4h_20p", 96.0), ("S4_MeanRev1h_10p", 24.0)]:
        tr_raw, _ = base_runs[ml_target]
        probs = build_purged_wf_ml_probs(tr_raw, purge_hours=purge_h, min_train=80)
        kw = configs[ml_target]
        tr_b, eq_b = simulate_strategy(**kw, fee=0.001, ml_probs=probs, ml_threshold=0.50)
        tr_s, eq_s = simulate_strategy(**kw, fee=0.0025, ml_probs=probs, ml_threshold=0.50)
        ml_name = f"ML_{ml_target}"
        base_runs[ml_name] = (tr_b, eq_b)
        stress_runs[ml_name] = (tr_s, eq_s)
        results["strategies"][ml_name] = {
            "dev_base": compute_metrics(tr_b, eq_b, DEV_START, DEV_END),
            "dev_stress": compute_metrics(tr_s, eq_s, DEV_START, DEV_END),
            "hold_base": compute_metrics(tr_b, eq_b, HOLD_START, HOLD_END),
            "hold_stress": compute_metrics(tr_s, eq_s, HOLD_START, HOLD_END),
        }

    # Combos (strictly Spot capital split)
    combo_defs = {
        "C1_Sweep4h10_50 + MeanRev1h_50": [("S1_Sweep4h_10p", 0.5), ("S4_MeanRev1h_10p", 0.5)],
        "C2_Sweep4h20_50 + MeanRev4h_50": [("S2_Sweep4h_20p", 0.5), ("S5_MeanRev4h_10p", 0.5)],
        "C3_Sweep4h20_50 + MeanRev1h_50": [("S2_Sweep4h_20p", 0.5), ("S4_MeanRev1h_10p", 0.5)],
        "C4_Sweep4h20_50 + Donchian4h_50": [("S2_Sweep4h_20p", 0.5), ("S6_Donchian4h_10p", 0.5)],
        "C5_Sweep4h20_40 + MR4h_30 + Donch4h_30": [("S2_Sweep4h_20p", 0.4), ("S5_MeanRev4h_10p", 0.3), ("S6_Donchian4h_10p", 0.3)],
        "C6_Sweep4h10_50 + Sweep1h_50": [("S1_Sweep4h_10p", 0.5), ("S3_Sweep1h_10p", 0.5)],
        "C7_Sweep4h20_50 + ML_MR1h_50": [("S2_Sweep4h_20p", 0.5), ("ML_S4_MeanRev1h_10p", 0.5)],
    }

    for cname, parts in combo_defs.items():
        b_comp = [(n, w, base_runs[n][1], base_runs[n][0]) for n, w in parts]
        s_comp = [(n, w, stress_runs[n][1], stress_runs[n][0]) for n, w in parts]
        results["combos"][cname] = {
            "dev_base": combine_portfolios(b_comp, DEV_START, DEV_END),
            "dev_stress": combine_portfolios(s_comp, DEV_START, DEV_END),
            "hold_base": combine_portfolios(b_comp, HOLD_START, HOLD_END),
            "hold_stress": combine_portfolios(s_comp, HOLD_START, HOLD_END),
        }

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
