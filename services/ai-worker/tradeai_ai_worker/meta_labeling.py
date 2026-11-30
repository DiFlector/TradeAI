from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

PAIRS_20 = [
    "BTC_USDT", "ETH_USDT", "SOL_USDT", "XRP_USDT", "DOGE_USDT",
    "ADA_USDT", "LINK_USDT", "AVAX_USDT", "LTC_USDT", "SUI_USDT",
    "NEAR_USDT", "TRX_USDT", "OP_USDT", "UNI_USDT", "BNB_USDT",
    "DOT_USDT", "FIL_USDT", "BCH_USDT", "XLM_USDT", "ICP_USDT",
]

FEATURE_COLS = [
    "atr_pct",
    "rsi14",
    "vol_ratio",
    "lower_wick_ratio",
    "body_ratio",
    "sweep_depth_atr",
    "dist_ema50_pct",
    "breadth_ratio",
    "btc_1d_bull_200",
    "btc_ret_24h",
    "rel_strength_vs_btc_24h",
]


def _load_pair_features(data_dir: Path, pair_file: str, btc_df: pd.DataFrame, btc_1d: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_feather(data_dir / f"{pair_file}-4h.feather").sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"], utc=True).astype("datetime64[ns, UTC]")
    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["volume"].astype(float)

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()
    atr_pct = atr14 / close.replace(0.0, np.nan)
    vol_ma20 = vol.rolling(20, min_periods=20).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rsi14 = 100.0 - (100.0 / (1.0 + gain / loss.replace(0.0, np.nan)))

    prev_low_20 = low.shift(1).rolling(20, min_periods=20).min()
    is_bull = close > open_
    sweep = is_bull & (low < prev_low_20) & (close > prev_low_20) & (vol > 1.3 * vol_ma20)
    ctx = (vol > 1.2 * vol_ma20) & ((close > ema50) | (rsi14 < 38.0))

    candle_range = (high - low).replace(0.0, np.nan)
    df["pair"] = pair_file
    df["atr_pct"] = atr_pct
    df["rsi14"] = rsi14
    df["vol_ratio"] = vol / vol_ma20.replace(0.0, np.nan)
    df["lower_wick_ratio"] = (np.minimum(open_, close) - low) / candle_range
    df["body_ratio"] = (close - open_).abs() / candle_range
    df["sweep_depth_atr"] = (prev_low_20 - low) / atr14.replace(0.0, np.nan)
    df["dist_ema50_pct"] = (close / ema50) - 1.0
    df["ret_24h"] = close.pct_change(6)
    df["sweep_ctx"] = (sweep & ctx).fillna(False).astype(int)

    # Присоединяем BTC 4h (24h доходность) и BTC 1d (строго предыдущая закрытая 1d свеча!)
    btc_small = btc_df[["date", "btc_ret_24h"]]
    df = df.merge(btc_small, on="date", how="left")
    df["rel_strength_vs_btc_24h"] = df["ret_24h"] - df["btc_ret_24h"]

    # Сдвигаем btc_1d на 1 день вперёд, чтобы на 4h барах дня D была видна только закрытая свеча D-1
    btc_1d_shifted = btc_1d[["date", "btc_1d_bull_200"]].copy()
    btc_1d_shifted["date"] = btc_1d_shifted["date"] + pd.Timedelta(days=1)
    df = pd.merge_asof(
        df.sort_values("date"),
        btc_1d_shifted.sort_values("date"),
        on="date",
        direction="backward",
    )
    df["btc_1d_bull_200"] = df["btc_1d_bull_200"].fillna(1).astype(float)
    return df


def _simulate_trade_outcome(df: pd.DataFrame, idx: int, fee_per_side: float = 0.001) -> tuple[float, pd.Timestamp]:
    """Симулирует сделку с входом на открытии idx+1, SL -1.5*ATR, TP +3.0*ATR, time_stop 24 свечи (96h)."""
    if idx + 1 >= len(df):
        return 0.0, df["date"].iloc[idx]
    entry_price = float(df["open"].iloc[idx + 1])
    atr_pct = float(df["atr_pct"].iloc[idx])
    sl_pct = max(-0.10, min(-0.02, -1.5 * atr_pct))
    tp_pct = min(0.25, max(0.025, 3.0 * atr_pct))
    sl_price = entry_price * (1.0 + sl_pct)
    tp_price = entry_price * (1.0 + tp_pct)

    max_idx = min(len(df) - 1, idx + 24)
    for j in range(idx + 1, max_idx + 1):
        lo = float(df["low"].iloc[j])
        hi = float(df["high"].iloc[j])
        # Консервативный порядок: если в одной свече задет и SL, и TP — считаем SL
        if lo <= sl_price:
            gross = (sl_price / entry_price) - 1.0
            return gross - 2.0 * fee_per_side, df["date"].iloc[j]
        if hi >= tp_price:
            gross = (tp_price / entry_price) - 1.0
            return gross - 2.0 * fee_per_side, df["date"].iloc[j]

    exit_price = float(df["close"].iloc[max_idx])
    gross = (exit_price / entry_price) - 1.0
    return gross - 2.0 * fee_per_side, df["date"].iloc[max_idx]


def run_meta_labeling_study(data_dir: str = "/freqtrade/user_data/data/bybit") -> None:
    dpath = Path(data_dir)
    btc_df = pd.read_feather(dpath / "BTC_USDT-4h.feather").sort_values("date").reset_index(drop=True)
    btc_df["date"] = pd.to_datetime(btc_df["date"], utc=True).astype("datetime64[ns, UTC]")
    btc_df["btc_ret_24h"] = btc_df["close"].astype(float).pct_change(6)

    btc_1d = pd.read_feather(dpath / "BTC_USDT-1d.feather").sort_values("date").reset_index(drop=True)
    btc_1d["date"] = pd.to_datetime(btc_1d["date"], utc=True).astype("datetime64[ns, UTC]")
    btc_1d["ema200"] = btc_1d["close"].astype(float).ewm(span=200, adjust=False).mean()
    btc_1d["btc_1d_bull_200"] = (btc_1d["close"].astype(float) > btc_1d["ema200"]).astype(int)

    dfs: dict[str, pd.DataFrame] = {}
    for p in PAIRS_20:
        dfs[p] = _load_pair_features(dpath, p, btc_df, btc_1d)

    # Считаем Breadth по всем 20 парам на каждой закрытой свече `date`
    sig_matrix = pd.concat(
        [df.set_index("date")["sweep_ctx"].rename(p) for p, df in dfs.items()],
        axis=1,
    ).fillna(0)
    breadth_series = sig_matrix.sum(axis=1)

    # Собираем датасет событий на Dev (2025-01-20 .. 2026-08-30) и отдельно Holdout (2026-08-30 .. 2026-11-28)
    events = []
    for p, df in dfs.items():
        df["breadth"] = df["date"].map(breadth_series).fillna(0)
        df["breadth_ratio"] = df["breadth"] / float(len(PAIRS_20))
        sig_idxs = df.index[(df["sweep_ctx"] == 1) & (df["breadth"] >= 3) & (df["atr_pct"] > 0)].tolist()
        for idx in sig_idxs:
            dt = df["date"].iloc[idx]
            if dt < pd.Timestamp("2025-01-20", tz="UTC") or dt >= pd.Timestamp("2026-11-28", tz="UTC"):
                continue
            net_ret, exit_dt = _simulate_trade_outcome(df, idx)
            row = {col: float(df[col].iloc[idx]) for col in FEATURE_COLS}
            row["date"] = dt
            row["exit_date"] = exit_dt
            row["pair"] = p
            row["net_ret"] = net_ret
            row["y"] = 1 if net_ret > 0 else 0
            events.append(row)

    ev_df = pd.DataFrame(events).sort_values("date").reset_index(drop=True)
    dev_df = ev_df[ev_df["date"] < pd.Timestamp("2026-08-30", tz="UTC")].reset_index(drop=True)
    print(f"Total 20-pair Sweep (Breadth>=3) events: Dev={len(dev_df)}, Holdout={len(ev_df)-len(dev_df)}")

    # Expanding Purged Walk-Forward на Dev (purge=96h, min_train=120, step=35)
    min_train = 120
    step = 35
    purge_delta = pd.Timedelta(hours=96)
    oof_preds = []

    for start_idx in range(min_train, len(dev_df), step):
        end_idx = min(len(dev_df), start_idx + step)
        test_slice = dev_df.iloc[start_idx:end_idx]
        test_start_dt = test_slice["date"].iloc[0]

        # Purge: берём в train только события, чьё закрытие строго ДО начала test_slice
        train_slice = dev_df.iloc[:start_idx]
        train_slice = train_slice[train_slice["exit_date"] <= (test_start_dt - pd.Timedelta(hours=4))]
        if len(train_slice) < 80 or train_slice["y"].nunique() < 2:
            continue

        model = lgb.LGBMClassifier(
            n_estimators=60,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.05,
            min_child_samples=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
        model.fit(train_slice[FEATURE_COLS], train_slice["y"])
        probs = model.predict_proba(test_slice[FEATURE_COLS])[:, 1]
        out = test_slice[["date", "pair", "net_ret", "y"]].copy()
        out["prob"] = probs
        oof_preds.append(out)

    oof = pd.concat(oof_preds, ignore_index=True)
    auc = roc_auc_score(oof["y"], oof["prob"])
    brier = brier_score_loss(oof["y"], oof["prob"])
    ll = log_loss(oof["y"], oof["prob"])
    print(f"OOF Purged Walk-Forward (n={len(oof)}): ROC-AUC={auc:.4f}, Brier={brier:.4f}, LogLoss={ll:.4f}")

    def _stats(sub: pd.DataFrame, label: str) -> None:
        if sub.empty:
            print(f"  {label:28s}: n=0")
            return
        # Простой равновзвешенный портфель по 5% на сделку (50 USDT на 1000 USDT)
        pnl_pct = sub["net_ret"].sum() * 5.0
        wins = sub["net_ret"][sub["net_ret"] > 0].sum()
        losses = abs(sub["net_ret"][sub["net_ret"] <= 0].sum())
        pf = wins / losses if losses > 0 else float("inf")
        wr = (sub["net_ret"] > 0).mean() * 100.0
        avg = sub["net_ret"].mean() * 100.0
        print(f"  {label:28s}: n={len(sub):3d} | Win%={wr:5.1f}% | Avg={avg:+5.2f}% | PF={pf:4.2f} | EstPnL={pnl_pct:+6.2f}%")

    print("OOF Comparison on identical Dev test events:")
    _stats(oof, "Baseline (no ML filter)")
    for thr in (0.40, 0.45, 0.50, 0.55):
        _stats(oof[oof["prob"] >= thr], f"LightGBM prob >= {thr:.2f}")


if __name__ == "__main__":
    run_meta_labeling_study()
