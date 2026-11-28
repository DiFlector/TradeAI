from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_1",
    "ret_4",
    "ret_16",
    "ema_ratio_9",
    "ema_ratio_21",
    "ema_ratio_50",
    "vol_16",
    "rsi_14",
    "range_pct",
    "vol_ratio_20",
]


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def build_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вычисляет строго каузальные признаки (используются только прошлые и текущая закрытая свеча).
    Изменение свечей с индексом > t не может влиять на значения в строке t.
    """
    out = pd.DataFrame(index=df.index)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    log_ret_1 = np.log(close / close.shift(1))
    out["ret_1"] = log_ret_1
    out["ret_4"] = np.log(close / close.shift(4))
    out["ret_16"] = np.log(close / close.shift(16))

    for span in (9, 21, 50):
        ema = close.ewm(span=span, adjust=False).mean()
        out[f"ema_ratio_{span}"] = (close / ema) - 1.0

    out["vol_16"] = log_ret_1.rolling(window=16, min_periods=16).std()

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

    out["range_pct"] = (high - low) / close.replace(0.0, np.nan)
    vol_ma = volume.rolling(window=20, min_periods=20).mean()
    out["vol_ratio_20"] = volume / vol_ma.replace(0.0, np.nan)
    return out


def build_forward_target(
    df: pd.DataFrame,
    *,
    horizon_candles: int = 4,
    cost_threshold: float = 0.002,
) -> tuple[pd.Series, pd.Series]:
    """
    Целевая переменная ТОЛЬКО для обучения/оценки (никогда не подаётся в признаки):
    - fwd_return: (close[t + horizon] / close[t]) - 1
    - y_binary: 1 если fwd_return > cost_threshold (покрывает round-trip комиссию), иначе 0.
    """
    close = df["close"].astype(float)
    fwd_return = (close.shift(-horizon_candles) / close) - 1.0
    y_binary = (fwd_return > cost_threshold).astype(float)
    y_binary[fwd_return.isna()] = np.nan
    return fwd_return, y_binary


def generate_purged_walk_forward_folds(
    n_samples: int,
    *,
    train_size: int,
    test_size: int,
    step_size: int,
    purge_candles: int = 8,
    embargo_candles: int = 4,
) -> list[WalkForwardFold]:
    """
    Хронологическое walk-forward разбиение без перемешивания с purge на границе train->test
    и embargo после test. Гарантирует отсутствие пересечения горизонтов меток.
    """
    if purge_candles < 1:
        raise ValueError("purge_candles должен быть >= 1 для исключения пересечения горизонтов.")
    if train_size <= 0 or test_size <= 0 or step_size <= 0:
        raise ValueError("Размеры окон должны быть положительными.")

    folds: list[WalkForwardFold] = []
    fold_id = 1
    train_start = 0

    while True:
        train_end = train_start + train_size
        test_start = train_end + purge_candles
        test_end = test_start + test_size
        if test_end > n_samples:
            break
        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        fold_id += 1
        train_start += step_size + embargo_candles

    return folds


def simulate_horizon_trades(
    probs: np.ndarray,
    fwd_returns: np.ndarray,
    *,
    prob_threshold: float,
    horizon_candles: int = 4,
    fee_per_side: float = 0.001,
    slippage_per_side: float = 0.0,
    stake_fraction: float = 0.10,
) -> dict[str, Any]:
    """
    Простая безперекрывающаяся симуляция спотовых сделок с горизонтом horizon_candles:
    при prob >= prob_threshold открывается 1 позиция на horizon_candles свечей,
    вычитается 2 * (fee_per_side + slippage_per_side).
    """
    cost_rt = 2.0 * (fee_per_side + slippage_per_side)
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    trade_returns: list[float] = []

    i = 0
    n = len(probs)
    while i < n:
        if np.isfinite(probs[i]) and np.isfinite(fwd_returns[i]) and probs[i] >= prob_threshold:
            net_r = float(fwd_returns[i]) - cost_rt
            trade_returns.append(net_r)
            equity *= 1.0 + stake_fraction * net_r
            peak = max(peak, equity)
            dd = (peak - equity) / peak
            max_dd = max(max_dd, dd)
            i += horizon_candles
        else:
            i += 1

    wins = sum(1 for r in trade_returns if r > 0)
    return {
        "trades": len(trade_returns),
        "wins": wins,
        "win_rate_pct": round((wins / len(trade_returns)) * 100.0, 2) if trade_returns else 0.0,
        "net_return_pct": round((equity - 1.0) * 100.0, 4),
        "max_drawdown_pct": round(max_dd * 100.0, 4),
    }


def compute_prob_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Вычисляет Brier score, log loss и сравнение с константным предсказателем частоты класса."""
    eps = 1e-7
    p = np.clip(y_prob, eps, 1.0 - eps)
    brier = float(np.mean((p - y_true) ** 2))
    logloss = float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))

    base_rate = float(np.clip(np.mean(y_true), eps, 1.0 - eps))
    base_brier = float(np.mean((base_rate - y_true) ** 2))
    base_logloss = float(-np.mean(y_true * np.log(base_rate) + (1.0 - y_true) * np.log(1.0 - base_rate)))

    return {
        "brier_score": round(brier, 6),
        "baseline_brier": round(base_brier, 6),
        "log_loss": round(logloss, 6),
        "baseline_log_loss": round(base_logloss, 6),
        "positive_rate": round(base_rate, 4),
    }
