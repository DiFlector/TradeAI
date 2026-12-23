from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.engine import Connection

from tradeai_backend.db import get_db_connection

router = APIRouter(prefix="/api/v1/risk", tags=["risk"])


def load_current_risk_context(conn: Connection) -> dict[str, Any] | None:
    """Читает последний предварительно собранный риск-контекст из app.dry_run_risk_contexts."""
    row = conn.execute(
        text(
            """
            SELECT id, account_scope, environment, observed_at, expires_at,
                   state_fingerprint, config_fingerprint, data_ready,
                   equity_quote, exposure_quote, daily_loss_pct, drawdown_pct,
                   daily_equity, peak_equity, daily_baseline_verified, continuous_history_verified,
                   reasons, provenance, instruments, spreads, created_at
            FROM app.dry_run_risk_contexts
            WHERE account_scope = 'freqtrade_dry_run'
            ORDER BY observed_at DESC, id DESC
            LIMIT 1
            """
        )
    ).mappings().first()
    if row is None:
        return None
    item = dict(row)
    for num_key in (
        "equity_quote",
        "exposure_quote",
        "daily_loss_pct",
        "drawdown_pct",
        "daily_equity",
        "peak_equity",
    ):
        if item.get(num_key) is not None:
            item[num_key] = float(item[num_key])
    return item


@router.get("/context")
def get_current_risk_context(conn: Connection = Depends(get_db_connection)) -> dict[str, Any]:
    """Read-only отдача предварительно подготовленного риск-снимка для confirm_trade_entry."""
    ctx = load_current_risk_context(conn)
    if ctx is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Предварительный риск-снимок ещё не сформирован.",
        )
    # Сериализация datetime в ISO UTC для простого разбора в Freqtrade
    out = dict(ctx)
    for dt_key in ("observed_at", "expires_at", "created_at"):
        if isinstance(out.get(dt_key), datetime):
            out[dt_key] = out[dt_key].isoformat()
    return out
