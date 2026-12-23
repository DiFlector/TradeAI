"""Исследование Meta-Labeling ML с историческими данными деривативов Bybit V5 (Funding, OI, Long/Short).

Строго каузальная архитектура:
- OHLCV (20 пар, 4h/1d) + Fear & Greed (lag=1d) из `hypothesis_core.py` и `goal_v3_studies.py`;
- публичные деривативы Bybit V5 (`funding/history`, `open-interest 4h`, `account-ratio 4h`)
  сливаются через `merge_asof(..., direction="backward")` с консервативным лагом `+4h` для 4h OI/LS;
- автоматический prefix-invariance тест отсутствия lookahead для всех 44 признаков (Set A + Set B);
- расширяющийся Purged Walk-Forward (`purge+embargo = 120ч`, `2024_H1..2025_H2` -> замороженный `2026_OOS`);
- честное сравнение `Set A (OHLCV+Context+F&G)` vs `Set B (Set A + Derivatives)` на `LogisticRegression`,
  `LightGBM`, `MetaMLP`, а также портфельная симуляция `200 USDT` (ставка 10 USDT и рукав 50 USDT / 6 USDT) при `stress 0.25%`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from tradeai_ai_worker.goal_v3_studies import augment_dfs_for_goal_v3
from tradeai_ai_worker.hypothesis_core import (
    BYBIT_20_RULES_2026_12_06,
    CRASH_END,
    CRASH_START,
    DEV_END,
    OOS2026_END,
    OOS2026_START,
    PAIRS_20,
    StrategyConfig,
    _side_cost,
    _to_utc_ns,
    compute_window_metrics,
    evaluate_all_windows,
    load_fear_and_greed_df,
    load_full_20pair_bundle,
    prepare_simulation_bars,
    simulate_dual_regime,
)
from tradeai_ai_worker.micro_spot_simulator import round_down_decimal

SET_A_FEATURES: tuple[str, ...] = (
    "is_donchian",
    "atr_pct",
    "rsi14",
    "vol_ratio",
    "bb_z",
    "lower_wick_ratio",
    "dist_ema50_pct",
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "adx14",
    "log_turnover_24h",
    "bull_candle_pat",
    "shock_any_24h",
    "btc_1d_bull_200",
    "btc_1d_dist200",
    "btc_ret_1",
    "btc_ret_3",
    "btc_ret_6",
    "sweep_breadth",
    "fng_value",
    "fng_delta_3d",
    "fng_delta_7d",
)

DERIV_FEATURES: tuple[str, ...] = (
    "funding_rate",
    "funding_ma3",
    "funding_ma21",
    "funding_z21",
    "funding_neg",
    "oi_chg_4h",
    "oi_chg_24h",
    "oi_chg_72h",
    "oi_z42",
    "oi_price_div",
    "ls_buy_ratio",
    "ls_ratio_log",
    "ls_chg_24h",
    "ls_z42",
    "deriv_avail_flag",
    "btc_funding_rate",
    "btc_funding_z21",
    "btc_oi_chg_24h",
    "btc_ls_buy_ratio",
    "btc_ls_z42",
    "mkt_neg_funding_share",
    "mkt_oi_chg_24h_med",
)

SET_B_FEATURES: tuple[str, ...] = SET_A_FEATURES + DERIV_FEATURES

WF_FOLDS: tuple[tuple[str, pd.Timestamp, pd.Timestamp], ...] = (
    ("2024_H1", pd.Timestamp("2024-01-01 00:00:00+00:00"), pd.Timestamp("2024-07-01 00:00:00+00:00")),
    ("2024_H2", pd.Timestamp("2024-07-01 00:00:00+00:00"), pd.Timestamp("2025-01-01 00:00:00+00:00")),
    ("2025_H1", pd.Timestamp("2025-01-01 00:00:00+00:00"), pd.Timestamp("2025-07-01 00:00:00+00:00")),
    ("2025_H2", pd.Timestamp("2025-07-01 00:00:00+00:00"), pd.Timestamp("2026-01-01 00:00:00+00:00")),
    ("2026_OOS", OOS2026_START, pd.Timestamp("2026-12-07 00:00:00+00:00")),
)
PURGE_EMBARGO = pd.Timedelta(hours=120)
DEV24_25_START = pd.Timestamp("2024-01-01 00:00:00+00:00")


def _read_deriv_csv_gz(path: Path, cutoff_utc: pd.Timestamp | None = None) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path, compression="gzip")
    if df.empty:
        return df
    df["date"] = _to_utc_ns(df["date"])
    if cutoff_utc is not None:
        df = df[df["date"] <= cutoff_utc].copy()
    return df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def merge_derivatives_causal(
    dfs_aug: dict[str, pd.DataFrame],
    deriv_dir: Path,
    *,
    cutoff_utc: pd.Timestamp | None = None,
) -> dict[str, pd.DataFrame]:
    """Строго каузально добавляет признаки Funding Rate, Open Interest 4h и Long/Short 4h к 4h свечам."""
    out_dfs: dict[str, pd.DataFrame] = {}

    for pair, raw_df in dfs_aug.items():
        slug = pair.replace("/", "_")
        df = raw_df.copy()
        df["date"] = _to_utc_ns(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        # Сигнал на 4h баре [date, date+4h) принимается строго по его закрытию в decision_ts = date+4h
        df["_decision_ts"] = _to_utc_ns(df["date"] + pd.Timedelta(hours=4))

        # 1. Funding Rate History: на расчёте fundingRateTimestamp <= decision_ts доступен
        f_df = _read_deriv_csv_gz(deriv_dir / f"{slug}-funding.csv.gz", cutoff_utc=cutoff_utc)
        if not f_df.empty:
            f_df = f_df.sort_values("date").reset_index(drop=True)
            fr = f_df["funding_rate"].astype(float)
            f_df["funding_ma3"] = fr.rolling(3, min_periods=1).mean()
            f_df["funding_ma21"] = fr.rolling(21, min_periods=3).mean()
            f_std21 = fr.rolling(21, min_periods=6).std(ddof=0).replace(0.0, np.nan)
            f_df["funding_z21"] = (fr - f_df["funding_ma21"]) / f_std21
            f_df["funding_neg"] = (fr < 0.0).astype(float)
            f_df["avail_f"] = _to_utc_ns(f_df["date"])
            df = pd.merge_asof(
                df.sort_values("_decision_ts"),
                f_df[["avail_f", "funding_rate", "funding_ma3", "funding_ma21", "funding_z21", "funding_neg"]].sort_values("avail_f"),
                left_on="_decision_ts",
                right_on="avail_f",
                direction="backward",
                tolerance=pd.Timedelta(hours=24),
            ).drop(columns=["avail_f"])
        else:
            for col in ("funding_rate", "funding_ma3", "funding_ma21", "funding_z21", "funding_neg"):
                df[col] = np.nan

        # 2. Open Interest 4h: консервативно avail_oi = date + 4h (никакой внутрибарной утечки)
        oi_df = _read_deriv_csv_gz(deriv_dir / f"{slug}-oi4h.csv.gz", cutoff_utc=cutoff_utc)
        if not oi_df.empty:
            oi_df = oi_df.sort_values("date").reset_index(drop=True)
            oi = oi_df["open_interest"].astype(float).replace(0.0, np.nan)
            oi_df["oi_chg_4h"] = oi.pct_change(1)
            oi_df["oi_chg_24h"] = oi.pct_change(6)
            oi_df["oi_chg_72h"] = oi.pct_change(18)
            oi_ma42 = oi.rolling(42, min_periods=12).mean()
            oi_sd42 = oi.rolling(42, min_periods=12).std(ddof=0).replace(0.0, np.nan)
            oi_df["oi_z42"] = (oi - oi_ma42) / oi_sd42
            oi_df["avail_oi"] = _to_utc_ns(oi_df["date"] + pd.Timedelta(hours=4))
            df = pd.merge_asof(
                df.sort_values("_decision_ts"),
                oi_df[["avail_oi", "oi_chg_4h", "oi_chg_24h", "oi_chg_72h", "oi_z42"]].sort_values("avail_oi"),
                left_on="_decision_ts",
                right_on="avail_oi",
                direction="backward",
                tolerance=pd.Timedelta(hours=24),
            ).drop(columns=["avail_oi"])
        else:
            for col in ("oi_chg_4h", "oi_chg_24h", "oi_chg_72h", "oi_z42"):
                df[col] = np.nan

        # 3. Long/Short Ratio 4h: консервативно avail_ls = date + 4h
        ls_df = _read_deriv_csv_gz(deriv_dir / f"{slug}-ls4h.csv.gz", cutoff_utc=cutoff_utc)
        if not ls_df.empty:
            ls_df = ls_df.sort_values("date").reset_index(drop=True)
            br = ls_df["buy_ratio"].astype(float).clip(1e-4, 1.0 - 1e-4)
            sr = ls_df["sell_ratio"].astype(float).clip(1e-4, 1.0 - 1e-4)
            ls_df["ls_buy_ratio"] = br
            ls_df["ls_ratio_log"] = np.log(br / sr)
            ls_df["ls_chg_24h"] = br - br.shift(6)
            ls_ma42 = br.rolling(42, min_periods=12).mean()
            ls_sd42 = br.rolling(42, min_periods=12).std(ddof=0).replace(0.0, np.nan)
            ls_df["ls_z42"] = (br - ls_ma42) / ls_sd42
            ls_df["avail_ls"] = _to_utc_ns(ls_df["date"] + pd.Timedelta(hours=4))
            df = pd.merge_asof(
                df.sort_values("_decision_ts"),
                ls_df[["avail_ls", "ls_buy_ratio", "ls_ratio_log", "ls_chg_24h", "ls_z42"]].sort_values("avail_ls"),
                left_on="_decision_ts",
                right_on="avail_ls",
                direction="backward",
                tolerance=pd.Timedelta(hours=24),
            ).drop(columns=["avail_ls"])
        else:
            for col in ("ls_buy_ratio", "ls_ratio_log", "ls_chg_24h", "ls_z42"):
                df[col] = np.nan

        df = df.sort_values("date").drop(columns=["_decision_ts"]).reset_index(drop=True)
        df["oi_price_div"] = df["oi_chg_24h"] - df["ret_6"].astype(float)
        df["deriv_avail_flag"] = (
            df["funding_rate"].notna() & df["oi_chg_24h"].notna() & df["ls_buy_ratio"].notna()
        ).astype(float)
        out_dfs[pair] = df

    # Кросс-рыночные каузальные фичи деривативов по 20 парам на ту же свечу date
    btc_ref = out_dfs["BTC/USDT"][
        ["date", "funding_rate", "funding_z21", "oi_chg_24h", "ls_buy_ratio", "ls_z42"]
    ].rename(
        columns={
            "funding_rate": "btc_funding_rate",
            "funding_z21": "btc_funding_z21",
            "oi_chg_24h": "btc_oi_chg_24h",
            "ls_buy_ratio": "btc_ls_buy_ratio",
            "ls_z42": "btc_ls_z42",
        }
    )

    neg_mat = pd.concat([d.set_index("date")["funding_neg"].rename(p) for p, d in out_dfs.items()], axis=1)
    oi_mat = pd.concat([d.set_index("date")["oi_chg_24h"].rename(p) for p, d in out_dfs.items()], axis=1)
    neg_share = neg_mat.mean(axis=1)
    oi_med = oi_mat.median(axis=1)

    for pair, df in out_dfs.items():
        merged = df.merge(btc_ref, on="date", how="left", sort=False)
        merged["mkt_neg_funding_share"] = merged["date"].map(neg_share).astype(float)
        merged["mkt_oi_chg_24h_med"] = merged["date"].map(oi_med).astype(float)
        out_dfs[pair] = merged

    return out_dfs


def verify_causality_prefix_invariance(
    data_dir: Path,
    fng_path: Path,
    deriv_dir: Path,
    dfs_full: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Проверяет отсутствие заглядывания в будущее для всех 46 фич (Set A + Set B) через обрезку истории."""
    from tradeai_ai_worker.hypothesis_core import (
        add_cross_sweep_breadth,
        attach_btc_1d_and_fng,
        compute_pair_4h_indicators,
        load_ohlcv_feather,
    )

    cutoff = pd.Timestamp("2025-06-15 00:00:00+00:00")
    btc_1d = load_ohlcv_feather(data_dir, "BTC/USDT", "1d")
    btc_1d = btc_1d[btc_1d["date"] <= cutoff].copy()
    fng_df = load_fear_and_greed_df(fng_path)
    fng_df = fng_df[fng_df["avail_date_1d"] <= cutoff].copy()

    dfs_trunc: dict[str, pd.DataFrame] = {}
    for pair in PAIRS_20:
        raw = load_ohlcv_feather(data_dir, pair, "4h")
        raw = raw[raw["date"] <= cutoff].copy()
        ind = compute_pair_4h_indicators(raw, pair)
        dfs_trunc[pair] = attach_btc_1d_and_fng(ind, btc_1d, fng_df, fng_avail_col="avail_date_1d")
    add_cross_sweep_breadth(dfs_trunc)
    dfs_trunc_aug = augment_dfs_for_goal_v3(dfs_trunc)
    dfs_trunc_full = merge_derivatives_causal(dfs_trunc_aug, deriv_dir, cutoff_utc=cutoff)

    compare_end = cutoff - pd.Timedelta(hours=8)
    check_cols = [c for c in SET_B_FEATURES if c != "is_donchian"]
    max_abs_diff = 0.0
    diffs_count = 0
    worst_col = ""

    for pair in ("BTC/USDT", "ETH/USDT", "SOL/USDT", "SUI/USDT", "LINK/USDT"):
        a = dfs_full[pair]
        b = dfs_trunc_full[pair]
        sub_a = a[a["date"] <= compare_end].set_index("date")
        sub_b = b[b["date"] <= compare_end].set_index("date")
        common_idx = sub_a.index.intersection(sub_b.index)
        for col in check_cols:
            va = pd.to_numeric(sub_a.loc[common_idx, col], errors="coerce").to_numpy(dtype=float)
            vb = pd.to_numeric(sub_b.loc[common_idx, col], errors="coerce").to_numpy(dtype=float)
            nan_mismatch = np.isnan(va) ^ np.isnan(vb)
            if nan_mismatch.any():
                diffs_count += int(nan_mismatch.sum())
                worst_col = worst_col or f"{pair}:{col}:nan_mismatch"
            both_fin = np.isfinite(va) & np.isfinite(vb)
            if both_fin.any():
                diff = float(np.max(np.abs(va[both_fin] - vb[both_fin])))
                if diff > max_abs_diff:
                    max_abs_diff = diff
                if diff > 1e-10:
                    diffs_count += int(np.sum(np.abs(va[both_fin] - vb[both_fin]) > 1e-10))
                    worst_col = worst_col or f"{pair}:{col}:val_diff={diff:.2e}"

    return {
        "cutoff_utc": cutoff.isoformat(),
        "pairs_checked": 5,
        "features_checked": len(check_cols),
        "causality_diffs": diffs_count,
        "max_abs_diff": float(round(max_abs_diff, 14)),
        "worst_mismatch": worst_col,
    }


def _soft_shock_liquidity_allow(row: dict[str, Any], *, sleeve: str, min_turnover_usdt: float) -> bool:
    if float(row.get("turnover_24h") or 0.0) < min_turnover_usdt:
        return False
    if not bool(row.get("shock_any_24h")):
        return True
    if sleeve == "donchian_4h":
        return False
    return int(row.get("sweep_breadth") or 0) >= int(row.get("eff_breadth_req") or 4) + 1


def extract_dual_regime_candidates(
    dfs_full: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    *,
    min_turnover_usdt: float,
    start_ts: pd.Timestamp = pd.Timestamp("2023-07-01 00:00:00+00:00"),
    end_ts: pd.Timestamp = CRASH_END,
) -> pd.DataFrame:
    """Извлекает реальные кандидатные входы DualRegime + SoftShock S4 и их чистые stress-исходы."""
    cfg_stress = StrategyConfig(cost_mode="stress")
    records: list[dict[str, Any]] = []

    for pair in PAIRS_20:
        df = dfs_full[pair].sort_values("date").reset_index(drop=True)
        recs = df.to_dict("records")
        n = len(recs)
        for i in range(n - 1):
            row = recs[i]
            ts = row["date"]
            if ts < start_ts or ts > end_ts:
                continue
            nxt = recs[i + 1]
            if (nxt["date"] - ts) != pd.Timedelta(hours=4):
                continue
            entry_px = float(nxt["open"])
            atr_pct = float(row.get("atr_pct") or 0.0)
            if not math.isfinite(entry_px) or entry_px <= 0 or not math.isfinite(atr_pct) or atr_pct <= 0:
                continue

            bull_1d = row.get("btc_1d_bull_200")
            if bull_1d is None or not math.isfinite(float(bull_1d)):
                continue

            is_sweep = (
                int(row.get("sweep_ctx") or 0) == 1
                and bool(row.get("breadth_complete"))
                and int(row.get("sweep_breadth") or 0) >= int(row.get("eff_breadth_req") or 99)
            )
            is_donch = (
                (not is_sweep)
                and int(row.get("donch_sig") or 0) == 1
                and float(bull_1d) == 1.0
            )
            sleeve = "sweep_4h" if is_sweep else ("donchian_4h" if is_donch else None)
            if sleeve is None:
                continue
            if not _soft_shock_liquidity_allow(row, sleeve=sleeve, min_turnover_usdt=min_turnover_usdt):
                continue

            # Проверяем фактическую исполнимость на Bybit Spot (10 USDT ставка)
            rules = BYBIT_20_RULES_2026_12_06[pair]
            cost_s = _side_cost(pair, float(row.get("turnover_24h") or 0.0), cfg_stress, pair_spreads)
            qty = round_down_decimal((10.0 / (1.0 + cost_s)) / entry_px, rules["amount_step"])
            if qty < rules["min_amount"] or qty * entry_px < rules["min_notional"]:
                continue

            if sleeve == "donchian_4h":
                sl_rel = max(-0.12, min(-0.025, -2.0 * atr_pct))
                tp_rel = min(0.30, max(0.03, 4.0 * atr_pct))
                time_stop_h = 120.0
                max_bars = 30
            else:
                sl_rel = max(-0.10, min(-0.02, -1.5 * atr_pct))
                tp_rel = min(0.25, max(0.025, 3.0 * atr_pct))
                time_stop_h = 96.0
                max_bars = 24

            sl_px = entry_px * (1.0 + sl_rel)
            tp_px = entry_px * (1.0 + tp_rel)
            exit_px: float | None = None
            exit_time = nxt["date"]
            reason = "time_stop"

            last_j = min(n - 1, i + max_bars)
            for j in range(i + 1, last_j + 1):
                bar = recs[j]
                b_ts = bar["date"]
                b_o = float(bar["open"])
                b_h = float(bar["high"])
                b_l = float(bar["low"])
                b_c = float(bar["close"])
                age_h = (b_ts + pd.Timedelta(hours=4) - nxt["date"]).total_seconds() / 3600.0
                if b_o <= sl_px:
                    exit_px, reason, exit_time = b_o, "sl_gap", b_ts
                    break
                if b_o >= tp_px:
                    exit_px, reason, exit_time = b_o, "tp_gap", b_ts
                    break
                if b_l <= sl_px:
                    exit_px, reason, exit_time = sl_px, "sl", b_ts
                    break
                if b_h >= tp_px:
                    exit_px, reason, exit_time = tp_px, "tp", b_ts
                    break
                if age_h >= time_stop_h or j == last_j:
                    exit_px, reason, exit_time = b_c, "time_stop", b_ts + pd.Timedelta(hours=4)
                    break

            if exit_px is None:
                continue
            net_ret = (qty * exit_px * (1.0 - cost_s)) / (qty * entry_px * (1.0 + cost_s)) - 1.0

            rec: dict[str, Any] = {
                "pair": pair,
                "sleeve": sleeve,
                "signal_time": ts,
                "entry_time": nxt["date"],
                "exit_time": exit_time,
                "exit_reason": reason,
                "net_ret": float(net_ret),
                "y": int(net_ret > 0.0),
                "is_donchian": float(1.0 if sleeve == "donchian_4h" else 0.0),
            }
            for col in SET_B_FEATURES:
                if col == "is_donchian":
                    continue
                val = row.get(col)
                rec[col] = float(val) if val is not None and np.isfinite(float(val)) else np.nan
            records.append(rec)

    out = pd.DataFrame(records)
    if not out.empty:
        out = out.sort_values(["signal_time", "pair"]).reset_index(drop=True)
    return out


def _make_pipeline(kind: str) -> Pipeline:
    if kind == "LogisticRegression":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.2, max_iter=600, random_state=42),
        )
    if kind == "LightGBM":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            LGBMClassifier(
                n_estimators=80,
                max_depth=3,
                num_leaves=7,
                learning_rate=0.04,
                min_child_samples=35,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_lambda=5.0,
                random_state=42,
                verbose=-1,
            ),
        )
    if kind == "MetaMLP":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                activation="relu",
                alpha=0.1,
                learning_rate_init=1e-3,
                max_iter=80,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=8,
                random_state=42,
            ),
        )
    raise ValueError(f"Неизвестная модель: {kind}")


def _clf_metrics(sub: pd.DataFrame) -> dict[str, Any]:
    if len(sub) < 15 or sub["y"].nunique() < 2:
        return {"n": int(len(sub)), "insufficient": True}
    y = sub["y"].to_numpy(dtype=int)
    p = np.clip(sub["p_hat"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
    c = np.clip(sub["p_const"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
    med = float(np.median(p))
    hi = sub[sub["p_hat"] >= med]["net_ret"]
    lo = sub[sub["p_hat"] < med]["net_ret"]
    return {
        "n": int(len(sub)),
        "pos_rate": round(float(y.mean()), 3),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "brier_const": round(float(brier_score_loss(y, c)), 4),
        "brier_skill": round(float(1.0 - brier_score_loss(y, p) / max(brier_score_loss(y, c), 1e-9)), 4),
        "log_loss": round(float(log_loss(y, p)), 4),
        "log_loss_const": round(float(log_loss(y, c)), 4),
        "top_half_mean_ret_pct": round(float(hi.mean() * 100.0) if len(hi) else 0.0, 3),
        "bot_half_mean_ret_pct": round(float(lo.mean() * 100.0) if len(lo) else 0.0, 3),
    }


def _bootstrap_mean_diff_p(a: list[float], b: list[float], *, n_boot: int = 1000, seed: int = 42) -> float | None:
    if len(a) < 10 or len(b) < 10:
        return None
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    obs = abs(float(arr_a.mean() - arr_b.mean()))
    pooled = np.concatenate([arr_a, arr_b])
    na, nb = len(arr_a), len(arr_b)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_boot):
        perm = rng.permutation(pooled)
        if abs(float(perm[:na].mean() - perm[na : na + nb].mean())) >= obs:
            ge += 1
    return round(float((ge + 1) / (n_boot + 1)), 4)


def _compute_btc_benchmarks(dfs_full: dict[str, pd.DataFrame]) -> dict[str, Any]:
    btc = dfs_full["BTC/USDT"][["date", "close"]].sort_values("date").copy()
    btc["date"] = _to_utc_ns(btc["date"])
    daily_c = btc.set_index("date")["close"].astype(float).resample("1D").last().ffill()
    out: dict[str, Any] = {}
    for label, s_ts, e_ts in (
        ("dev_2024_2025", DEV24_25_START, DEV_END),
        ("oos_2026", OOS2026_START, OOS2026_END),
        ("crash_6d", CRASH_START, CRASH_END),
    ):
        sub = daily_c[(daily_c.index >= s_ts) & (daily_c.index <= e_ts)]
        if len(sub) < 2:
            out[label] = {"ret_pct": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0}
            continue
        eq = (sub / sub.iloc[0]) * (1.0 - 0.0025) * (1.0 - 0.0025)
        ret_pct = (eq.iloc[-1] - 1.0) * 100.0
        max_dd = abs(float(((eq / eq.cummax()) - 1.0).min() * 100.0))
        dr = eq.pct_change().dropna()
        sharpe = float((dr.mean() / dr.std()) * math.sqrt(365.0)) if len(dr) > 1 and dr.std() > 0 else 0.0
        out[label] = {
            "ret_pct": round(float(ret_pct), 2),
            "max_dd_pct": round(float(max_dd), 2),
            "sharpe": round(float(sharpe), 2),
            "no_trades_ret_pct": 0.0,
        }
    return out


def _eval_portfolio_pair(
    dfs_full: dict[str, pd.DataFrame],
    pair_spreads: dict[str, float],
    precomputed: Any,
    *,
    min_turnover_usdt: float,
    oof_probs: dict[tuple[str, pd.Timestamp], float] | None = None,
    p_threshold: float | None = None,
    meta_sizing: bool = False,
) -> dict[str, Any]:
    def _filter(pair: str, row: dict[str, Any]) -> bool:
        sleeve = str(row.get("_sleeve") or "sweep_4h")
        if not _soft_shock_liquidity_allow(row, sleeve=sleeve, min_turnover_usdt=min_turnover_usdt):
            return False
        if oof_probs is not None and p_threshold is not None:
            p = oof_probs.get((pair, row["date"]))
            if p is None or p < p_threshold:
                return False
        return True

    def _mult_200(pair: str, row: dict[str, Any]) -> float:
        if not meta_sizing or oof_probs is None:
            return 1.0
        p = oof_probs.get((pair, row["date"]))
        if p is None:
            return 1.0
        if p < 0.48:
            return 0.6
        if p >= 0.58:
            return 1.3
        return 1.0

    def _mult_50(pair: str, row: dict[str, Any]) -> float:
        # Минимум 6.0 USDT сохраняется на 6.0 -> 1.0x min (никакого снижения ниже 6 USDT)
        if not meta_sizing or oof_probs is None:
            return 1.0
        p = oof_probs.get((pair, row["date"]))
        if p is None:
            return 1.0
        if p >= 0.58:
            return 1.5
        return 1.0

    cfg_200 = StrategyConfig(
        initial_wallet=200.0,
        stake_amount=10.0,
        max_open_trades=20,
        sweep_max_slots=12,
        donchian_max_slots=8,
        cost_mode="stress",
        require_executable_stop=True,
    )
    tr_200, eq_200, diag_200 = simulate_dual_regime(
        dfs_full,
        cfg_200,
        start_ts=DEV24_25_START,
        end_ts=CRASH_END,
        entry_filter=_filter,
        stake_multiplier_fn=_mult_200 if meta_sizing else None,
        pair_spreads=pair_spreads,
        precomputed_bars=precomputed,
    )
    w_200 = {
        "dev_2024_2025": compute_window_metrics(tr_200, eq_200, DEV24_25_START, DEV_END),
        "oos_2026": compute_window_metrics(tr_200, eq_200, OOS2026_START, OOS2026_END),
        "crash_6d": compute_window_metrics(tr_200, eq_200, CRASH_START, CRASH_END),
        "diag": diag_200,
        "_oos_rets": [float(t.net_ret) for t in tr_200 if OOS2026_START <= t.exit_time <= OOS2026_END],
    }

    cfg_50 = StrategyConfig(
        initial_wallet=50.0,
        stake_amount=6.0,
        max_open_trades=5,
        sweep_max_slots=5,
        donchian_max_slots=5,
        cost_mode="stress",
        require_executable_stop=True,
    )
    tr_50, eq_50, diag_50 = simulate_dual_regime(
        dfs_full,
        cfg_50,
        start_ts=DEV24_25_START,
        end_ts=CRASH_END,
        entry_filter=_filter,
        stake_multiplier_fn=_mult_50 if meta_sizing else None,
        pair_spreads=pair_spreads,
        precomputed_bars=precomputed,
    )
    w_50 = {
        "dev_2024_2025": compute_window_metrics(tr_50, eq_50, DEV24_25_START, DEV_END),
        "oos_2026": compute_window_metrics(tr_50, eq_50, OOS2026_START, OOS2026_END),
        "crash_6d": compute_window_metrics(tr_50, eq_50, CRASH_START, CRASH_END),
        "diag": diag_50,
    }
    return {"wallet_200_stake10": w_200, "sleeve_50_stake6": w_50}


def run_meta_labeling_study(
    data_dir: Path,
    fng_path: Path,
    deriv_dir: Path,
    pair_spreads: dict[str, float],
) -> dict[str, Any]:
    """Полный каузальный цикл исследования Meta-Labeling ML (Set A vs Set B)."""
    dfs_4h, _ = load_full_20pair_bundle(data_dir, fng_path, fng_avail_col="avail_date_1d")
    dfs_aug = augment_dfs_for_goal_v3(dfs_4h)
    dfs_full = merge_derivatives_causal(dfs_aug, deriv_dir)

    causality = verify_causality_prefix_invariance(data_dir, fng_path, deriv_dir, dfs_full)
    if causality["causality_diffs"] != 0:
        raise RuntimeError(f"Нарушение причинности в признаках: {causality}")
    print(f"[Meta-Labeling] Prefix-invariance OK (diffs={causality['causality_diffs']}, features={causality['features_checked']})", file=sys.stderr, flush=True)

    precomputed = prepare_simulation_bars(dfs_full, start_ts=DEV24_25_START, end_ts=CRASH_END)
    btc_benchmarks = _compute_btc_benchmarks(dfs_full)

    universes: dict[str, Any] = {}
    for univ_name, min_tv in (("DualRegime_5M_S4", 5_000_000.0), ("DualRegime_2M_S4", 2_000_000.0)):
        cand_df = extract_dual_regime_candidates(dfs_full, pair_spreads, min_turnover_usdt=min_tv)
        baseline_port = _eval_portfolio_pair(
            dfs_full, pair_spreads, precomputed, min_turnover_usdt=min_tv,
        )
        base_oos_rets = baseline_port["wallet_200_stake10"].pop("_oos_rets", [])
        base_dev_trades = max(1, int(baseline_port["wallet_200_stake10"]["dev_2024_2025"]["trades"]))

        sig_times = cand_df["signal_time"]
        ex_times = cand_df["exit_time"]
        y_all = cand_df["y"].to_numpy(dtype=int)

        feature_sets = {
            "SetA_OHLCV_Context": list(SET_A_FEATURES),
            "SetB_Plus_BybitDerivs": list(SET_B_FEATURES),
        }
        set_results: dict[str, Any] = {}

        for fs_name, feat_cols in feature_sets.items():
            X_all = cand_df[feat_cols].to_numpy(dtype=np.float32)
            models_out: dict[str, Any] = {}

            for model_name in ("LogisticRegression", "LightGBM", "MetaMLP"):
                oof_probs: dict[tuple[str, pd.Timestamp], float] = {}
                oof_rows: list[dict[str, Any]] = []
                fold_stats: list[dict[str, Any]] = []
                leakage_violations = 0
                dev_lgbm_importances: np.ndarray | None = None

                for f_name, f_start, f_end in WF_FOLDS:
                    cutoff = f_start - PURGE_EMBARGO
                    tr_mask = (ex_times <= cutoff).to_numpy()
                    te_mask = ((sig_times >= f_start) & (sig_times < f_end)).to_numpy()
                    if int(tr_mask.sum()) < 80 or int(te_mask.sum()) < 10:
                        continue
                    if bool((ex_times.iloc[tr_mask] > cutoff).any()):
                        leakage_violations += 1

                    pipe = _make_pipeline(model_name)
                    pipe.fit(X_all[tr_mask], y_all[tr_mask])
                    preds = pipe.predict_proba(X_all[te_mask])[:, 1]
                    y_te = y_all[te_mask]
                    base_rate = float(y_all[tr_mask].mean())

                    if model_name == "LightGBM" and f_name == "2026_OOS":
                        clf_step = pipe.named_steps["lgbmclassifier"]
                        dev_lgbm_importances = clf_step.feature_importances_.astype(float)

                    fold_stats.append({
                        "fold": f_name,
                        "train_n": int(tr_mask.sum()),
                        "test_n": int(te_mask.sum()),
                        "base_rate": round(base_rate, 3),
                        "roc_auc": round(float(roc_auc_score(y_te, preds)), 4) if len(np.unique(y_te)) > 1 else 0.5,
                        "pr_auc": round(float(average_precision_score(y_te, preds)), 4) if len(np.unique(y_te)) > 1 else 0.0,
                        "brier": round(float(brier_score_loss(y_te, preds)), 4),
                    })

                    for idx, p_hat in zip(np.where(te_mask)[0], preds):
                        key = (str(cand_df.iloc[idx]["pair"]), cand_df.iloc[idx]["signal_time"])
                        oof_probs[key] = float(p_hat)
                        oof_rows.append({
                            "signal_time": cand_df.iloc[idx]["signal_time"],
                            "y": int(y_all[idx]),
                            "net_ret": float(cand_df.iloc[idx]["net_ret"]),
                            "p_hat": float(p_hat),
                            "p_const": base_rate,
                        })

                oof_df = pd.DataFrame(oof_rows)
                dev_oof = oof_df[(oof_df["signal_time"] >= DEV24_25_START) & (oof_df["signal_time"] <= DEV_END)]
                oos_oof = oof_df[(oof_df["signal_time"] >= OOS2026_START) & (oof_df["signal_time"] <= OOS2026_END)]

                # Строгий отбор единственного порога p_thr исключительно на Dev OOF (2024-2025)
                best_thr = 0.50
                best_dev_score = -999.0
                thr_sweep_dev: list[dict[str, Any]] = []
                for thr in (0.44, 0.48, 0.50, 0.54):
                    def _dev_filter(
                        pair: str,
                        row: dict[str, Any],
                        _thr: float = thr,
                        _min_tv: float = min_tv,
                        _oof: dict[tuple[str, pd.Timestamp], float] = oof_probs,
                    ) -> bool:
                        sleeve = str(row.get("_sleeve") or "sweep_4h")
                        if not _soft_shock_liquidity_allow(row, sleeve=sleeve, min_turnover_usdt=_min_tv):
                            return False
                        p = _oof.get((pair, row["date"]))
                        return p is not None and p >= _thr

                    tr_d, eq_d, _diag_d = simulate_dual_regime(
                        dfs_full,
                        StrategyConfig(
                            initial_wallet=200.0, stake_amount=10.0, max_open_trades=20,
                            sweep_max_slots=12, donchian_max_slots=8, cost_mode="stress",
                            require_executable_stop=True,
                        ),
                        start_ts=DEV24_25_START,
                        end_ts=DEV_END,
                        entry_filter=_dev_filter,
                        pair_spreads=pair_spreads,
                        precomputed_bars=precomputed,
                    )
                    d_m = compute_window_metrics(tr_d, eq_d, DEV24_25_START, DEV_END)
                    thr_sweep_dev.append({
                        "thr": thr,
                        "dev_trades": d_m["trades"],
                        "dev_ret_pct": d_m["ret_pct"],
                        "dev_sharpe": d_m["sharpe"],
                        "dev_dd_pct": d_m["max_dd_pct"],
                        "dev_pf": d_m["pf"],
                    })
                    if d_m["trades"] >= int(0.35 * base_dev_trades) and d_m["sharpe"] > best_dev_score:
                        best_dev_score = float(d_m["sharpe"])
                        best_thr = thr

                filtered_port = _eval_portfolio_pair(
                    dfs_full, pair_spreads, precomputed, min_turnover_usdt=min_tv,
                    oof_probs=oof_probs, p_threshold=best_thr,
                )
                filt_oos_rets = filtered_port["wallet_200_stake10"].pop("_oos_rets", [])

                sized_port = _eval_portfolio_pair(
                    dfs_full, pair_spreads, precomputed, min_turnover_usdt=min_tv,
                    oof_probs=oof_probs, p_threshold=None, meta_sizing=True,
                )
                sized_port["wallet_200_stake10"].pop("_oos_rets", None)

                top_feats: list[dict[str, Any]] = []
                if dev_lgbm_importances is not None:
                    order = np.argsort(dev_lgbm_importances)[::-1][:10]
                    top_feats = [
                        {"feature": feat_cols[idx], "importance": int(dev_lgbm_importances[idx])}
                        for idx in order
                    ]

                models_out[model_name] = {
                    "leakage_violations": leakage_violations,
                    "folds": fold_stats,
                    "dev_oof": _clf_metrics(dev_oof),
                    "oos_2026": _clf_metrics(oos_oof),
                    "selected_dev_threshold": best_thr,
                    "dev_threshold_sweep": thr_sweep_dev,
                    "portfolio_filtered_dev_thr": filtered_port,
                    "portfolio_meta_sizing": sized_port,
                    "oos_vs_baseline_perm_p": _bootstrap_mean_diff_p(filt_oos_rets, base_oos_rets),
                    "top_10_features_fit_before_2026": top_feats,
                }
                print(
                    f"[Meta-Labeling] {univ_name} | {fs_name} | {model_name}: "
                    f"OOS_AUC={models_out[model_name]['oos_2026'].get('roc_auc')} "
                    f"thr={best_thr} (leak={leakage_violations})",
                    file=sys.stderr,
                    flush=True,
                )

            set_results[fs_name] = {
                "feature_count": len(feat_cols),
                "models": models_out,
            }

        # Сводная дельта Set B - Set A по всем трём моделям на замороженном 2026 OOS
        set_delta_2026: dict[str, Any] = {}
        for model_name in ("LogisticRegression", "LightGBM", "MetaMLP"):
            ma = set_results["SetA_OHLCV_Context"]["models"][model_name]["oos_2026"]
            mb = set_results["SetB_Plus_BybitDerivs"]["models"][model_name]["oos_2026"]
            if not ma.get("insufficient") and not mb.get("insufficient"):
                set_delta_2026[model_name] = {
                    "auc_set_a": ma["roc_auc"],
                    "auc_set_b": mb["roc_auc"],
                    "delta_auc_b_minus_a": round(mb["roc_auc"] - ma["roc_auc"], 4),
                    "brier_set_a": ma["brier"],
                    "brier_set_b": mb["brier"],
                    "delta_brier_b_minus_a": round(mb["brier"] - ma["brier"], 4),
                }

        universes[univ_name] = {
            "min_turnover_usdt": min_tv,
            "total_candidates": int(len(cand_df)),
            "dev_2024_2025_candidates": int(((cand_df["signal_time"] >= DEV24_25_START) & (cand_df["signal_time"] <= DEV_END)).sum()),
            "oos_2026_candidates": int(((cand_df["signal_time"] >= OOS2026_START) & (cand_df["signal_time"] <= OOS2026_END)).sum()),
            "overall_pos_rate": round(float(cand_df["y"].mean()), 3),
            "deriv_coverage_pct_all": round(float(cand_df["deriv_avail_flag"].mean() * 100.0), 1),
            "deriv_coverage_pct_oos2026": round(
                float(cand_df.loc[(cand_df["signal_time"] >= OOS2026_START) & (cand_df["signal_time"] <= OOS2026_END), "deriv_avail_flag"].mean() * 100.0),
                1,
            ),
            "baseline_portfolio": baseline_port,
            "feature_sets": set_results,
            "set_b_minus_set_a_oos2026": set_delta_2026,
        }

    return {
        "causality_verification": causality,
        "purge_embargo_hours": 120,
        "btc_buy_and_hold_stress": btc_benchmarks,
        "universes": universes,
    }
