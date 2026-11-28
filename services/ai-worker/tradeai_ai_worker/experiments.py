from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine


def compute_buy_and_hold_metrics(
    df: pd.DataFrame,
    *,
    start_ts: str,
    end_ts: str,
    fee_per_side: float = 0.001,
    extra_slippage_per_side: float = 0.0,
) -> dict[str, Any]:
    """Считает метрики Buy-and-Hold на заданном интервале UTC с учётом комиссий."""
    ts = pd.to_datetime(df["date"], utc=True)
    mask = (ts >= pd.Timestamp(start_ts, tz="UTC")) & (ts < pd.Timestamp(end_ts, tz="UTC"))
    sub = df.loc[mask].sort_values("date")
    if len(sub) < 2:
        raise ValueError("Недостаточно свечей для расчёта Buy-and-Hold.")

    cost_side = fee_per_side + extra_slippage_per_side
    entry_px = float(sub["close"].iloc[0]) * (1.0 + cost_side)
    exit_px = float(sub["close"].iloc[-1]) * (1.0 - cost_side)
    net_return_pct = ((exit_px / entry_px) - 1.0) * 100.0

    closes = sub["close"].astype(float).to_numpy()
    running_max = np.maximum.accumulate(closes)
    drawdowns = (closes / running_max - 1.0) * 100.0
    max_dd_pct = float(abs(drawdowns.min()))

    return {
        "net_return_pct": round(net_return_pct, 4),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "trades": 1,
        "exposure_pct": 100.0,
        "fee_per_side_pct": round(fee_per_side * 100.0, 4),
        "extra_slippage_per_side_pct": round(extra_slippage_per_side * 100.0, 4),
        "start_close": round(float(sub["close"].iloc[0]), 2),
        "end_close": round(float(sub["close"].iloc[-1]), 2),
    }


def apply_slippage_stress_to_trades(
    trades_returns: list[float],
    *,
    extra_slippage_per_side: float,
) -> dict[str, Any]:
    """
    Сценарный анализ дополнительного спреда/проскальзывания поверх комиссий бэктеста.
    Каждая сделка уменьшается на 2 * extra_slippage_per_side (вход + выход).
    """
    if not trades_returns:
        return {
            "trades": 0,
            "net_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate_pct": 0.0,
        }

    adj = [r - 2.0 * extra_slippage_per_side for r in trades_returns]
    equity = np.cumprod([1.0 + r * 0.1 for r in adj])  # stake_amount=100 из wallet=1000 (10%)
    peaks = np.maximum.accumulate(equity)
    dd = abs(float(((equity / peaks) - 1.0).min())) * 100.0
    net_ret = (float(equity[-1]) - 1.0) * 100.0
    win_rate = (sum(1 for r in adj if r > 0) / len(adj)) * 100.0
    return {
        "trades": len(adj),
        "net_return_pct": round(net_ret, 4),
        "max_drawdown_pct": round(dd, 4),
        "win_rate_pct": round(win_rate, 2),
        "extra_slippage_per_side_pct": round(extra_slippage_per_side * 100.0, 4),
    }


def record_experiment(
    engine: Engine,
    *,
    run_id: str,
    name: str,
    stage: str,
    hypothesis: str,
    strategy_name: str,
    model_name: str | None,
    pair: str,
    timeframe: str,
    status: str,
    config_snapshot: dict[str, Any],
    metrics: dict[str, Any],
    limitations: str,
) -> int:
    """Идемпотентно сохраняет или обновляет карточку эксперимента в app.experiments."""
    with engine.begin() as conn:
        exp_id = conn.execute(
            text(
                """
                INSERT INTO app.experiments (
                    run_id, name, stage, hypothesis, strategy_name, model_name,
                    pair, timeframe, status, config_snapshot, metrics, limitations
                )
                VALUES (
                    :run_id, :name, :stage, :hypothesis, :strategy_name, :model_name,
                    :pair, :timeframe, :status, CAST(:config_snapshot AS jsonb),
                    CAST(:metrics AS jsonb), :limitations
                )
                ON CONFLICT (run_id)
                DO UPDATE SET
                    name = EXCLUDED.name,
                    stage = EXCLUDED.stage,
                    hypothesis = EXCLUDED.hypothesis,
                    strategy_name = EXCLUDED.strategy_name,
                    model_name = EXCLUDED.model_name,
                    status = EXCLUDED.status,
                    config_snapshot = EXCLUDED.config_snapshot,
                    metrics = EXCLUDED.metrics,
                    limitations = EXCLUDED.limitations
                RETURNING id
                """
            ),
            {
                "run_id": run_id,
                "name": name,
                "stage": stage,
                "hypothesis": hypothesis,
                "strategy_name": strategy_name,
                "model_name": model_name,
                "pair": pair,
                "timeframe": timeframe,
                "status": status,
                "config_snapshot": json.dumps(config_snapshot),
                "metrics": json.dumps(metrics),
                "limitations": limitations,
            },
        ).scalar_one()
    return int(exp_id)
