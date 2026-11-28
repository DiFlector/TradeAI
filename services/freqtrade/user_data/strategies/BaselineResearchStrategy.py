from __future__ import annotations

import json
import logging
import os
import urllib.request
from datetime import datetime, timezone

from pandas import DataFrame

from freqtrade.enums import RunMode
from freqtrade.strategy import IStrategy
from tradeai_shared.risk_guard import RiskLimits, RiskSnapshot, evaluate_entry_risk

logger = logging.getLogger(__name__)


class BaselineResearchStrategy(IStrategy):
    """
    Базовая исследовательская стратегия (Этап 2 + риск-фильтры Этапа 4 ROADMAP).
    - Только spot (can_short = False), только закрытые свечи.
    - В режиме dry-run проверяет Kill Switch и лимиты из backend (fail-closed).
    """

    INTERFACE_VERSION = 3
    can_short: bool = False
    timeframe: str = "15m"
    process_only_new_candles: bool = True
    startup_candle_count: int = 100

    minimal_roi: dict[str, float] = {
        "0": 0.02,
        "60": 0.01,
        "120": 0.0,
    }
    stoploss: float = -0.02
    use_exit_signal: bool = True
    exit_profit_only: bool = False
    ignore_roi_if_entry_signal: bool = False

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema_fast"] = dataframe["close"].ewm(span=9, adjust=False).mean()
        dataframe["ema_slow"] = dataframe["close"].ewm(span=21, adjust=False).mean()
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (dataframe["ema_fast"] > dataframe["ema_slow"])
            & (dataframe["ema_fast"].shift(1) <= dataframe["ema_slow"].shift(1))
            & (dataframe["volume"] > 0),
            "enter_long",
        ] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (dataframe["ema_fast"] < dataframe["ema_slow"])
            & (dataframe["ema_fast"].shift(1) >= dataframe["ema_slow"].shift(1)),
            "exit_long",
        ] = 1
        return dataframe

    def _fetch_runtime_settings(self) -> dict | None:
        url = os.getenv("TRADEAI_SETTINGS_URL", "http://backend:8000/api/v1/settings")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status != 200:
                    return None
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            logger.warning("Fail-closed: не удалось получить runtime_settings (%s)", type(exc).__name__)
            return None

    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time: datetime,
        entry_tag: str | None,
        side: str,
        **kwargs,
    ) -> bool:
        if side != "long":
            return False
        # В backtest/hyperopt внешние HTTP-настройки не опрашиваются
        if self.dp and self.dp.runmode in (RunMode.BACKTEST, RunMode.HYPEROPT):
            return True

        runtime = self._fetch_runtime_settings()
        if runtime is None:
            return False

        limits = RiskLimits(
            allowed_pairs=frozenset(self.config.get("exchange", {}).get("pair_whitelist", ["BTC/USDT"])),
            max_open_trades=int(runtime.get("max_open_trades", 1)),
            max_daily_loss_pct=float(runtime.get("max_daily_loss_pct", 3.0)),
            max_drawdown_pct=float(runtime.get("max_drawdown_pct", 10.0)),
        )
        snapshot = RiskSnapshot(
            pair=pair,
            order_quote=float(amount * rate),
            order_price=float(rate),
            now_utc=current_time.astimezone(timezone.utc) if current_time.tzinfo else current_time.replace(tzinfo=timezone.utc),
            last_candle_ts=current_time.astimezone(timezone.utc) if current_time.tzinfo else current_time.replace(tzinfo=timezone.utc),
            kill_switch_active=bool(runtime.get("kill_switch_active", True)),
            entries_enabled=bool(runtime.get("dry_run_entries_enabled", False)),
            state_known=True,
            exchange_healthy=True,
        )
        decision = evaluate_entry_risk(snapshot, limits)
        if not decision.allowed:
            logger.warning("Вход по %s заблокирован risk_guard: %s", pair, "; ".join(decision.reasons))
        return decision.allowed
