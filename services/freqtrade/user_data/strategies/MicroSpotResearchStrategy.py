from __future__ import annotations

import json
import logging
import os
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from freqtrade.enums import RunMode
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, stoploss_from_open
from pandas import DataFrame

from tradeai_shared.entry_risk_evaluator import (
    evaluate_precomputed_entry_risk,
    record_risk_entry_decision,
)
from tradeai_shared.risk_guard import round_down_to_step

logger = logging.getLogger(__name__)


class MicroSpotResearchStrategy(IStrategy):
    """
    Исследовательская стратегия micro-spot v2 (H6_micro_sweep_atr, строго Spot и dry-run).
    - Использует только закрытые свечи (process_only_new_candles=True) и строго каузальные индикаторы.
    - Вход: Liquidity Sweep Pin на 1h:
      low < min(low[t-20..t-1]), close > min(low[t-20..t-1]), close > open,
      volume > 1.3 * SMA20(volume), (close > EMA50 | RSI14 < 38).
    - Выход: TP = clip(2.5 * ATR14_pct, 1.2%, 12.0%), SL = clip(1.25 * ATR14_pct, 0.6%, 6.0%),
      time_stop = 24 часа.
    - В dry_run выполняет fail-closed проверку tradeai_shared.entry_risk_evaluator.
    """

    INTERFACE_VERSION = 3
    can_short: bool = False
    timeframe: str = "1h"
    process_only_new_candles: bool = True
    startup_candle_count: int = 200

    minimal_roi: dict[str, float] = {"0": 100.0}
    stoploss: float = -0.06
    use_custom_stoploss: bool = True
    use_exit_signal: bool = True
    exit_profit_only: bool = False

    tp_atr_mult: float = 2.5
    sl_atr_mult: float = 1.25
    time_stop_hours: float = 24.0

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        o = dataframe["open"].astype(float)
        h = dataframe["high"].astype(float)
        l = dataframe["low"].astype(float)
        c = dataframe["close"].astype(float)
        v = dataframe["volume"].astype(float)

        prev_close = c.shift(1)
        tr = pd.concat([(h - l), (h - prev_close).abs(), (l - prev_close).abs()], axis=1).max(axis=1)
        dataframe["atr14"] = tr.rolling(window=14, min_periods=14).mean()
        dataframe["atr_pct"] = dataframe["atr14"] / c.replace(0.0, np.nan)
        dataframe["vol_ma20"] = v.rolling(window=20, min_periods=20).mean()
        dataframe["ema50"] = c.ewm(span=50, adjust=False).mean()

        delta = c.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
        rs = gain / loss.replace(0.0, np.nan)
        dataframe["rsi14"] = 100.0 - (100.0 / (1.0 + rs))
        dataframe["prev_low_20"] = l.shift(1).rolling(window=20, min_periods=20).min()
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        dataframe["enter_tag"] = ""
        o = dataframe["open"].astype(float)
        l = dataframe["low"].astype(float)
        c = dataframe["close"].astype(float)
        v = dataframe["volume"].astype(float)

        cond = (
            (c > o)
            & (l < dataframe["prev_low_20"])
            & (c > dataframe["prev_low_20"])
            & (v > 1.3 * dataframe["vol_ma20"])
            & ((c > dataframe["ema50"]) | (dataframe["rsi14"] < 38.0))
            & (dataframe["atr_pct"] > 0)
            & (v > 0)
        )
        dataframe.loc[cond, ["enter_long", "enter_tag"]] = (1, "micro_sweep_1h")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe

    def _get_entry_atr_pct(self, pair: str, trade: Trade) -> float | None:
        cached = trade.get_custom_data("entry_atr_pct")
        if cached is not None:
            try:
                val = float(cached)
                return val if np.isfinite(val) and val > 0 else None
            except (TypeError, ValueError):
                return None
        if not self.dp:
            return None
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None
        open_dt = pd.to_datetime(trade.open_date_utc, utc=True)
        signal_start = open_dt.floor("1h") - pd.Timedelta(hours=1)
        past = df.loc[pd.to_datetime(df["date"], utc=True) == signal_start]
        if len(past) != 1:
            return None
        val = float(past["atr_pct"].iloc[0])
        if not np.isfinite(val) or val <= 0:
            return None
        trade.set_custom_data("entry_atr_pct", val)
        return val

    def custom_stoploss(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        after_fill: bool,
        **kwargs,
    ) -> float | None:
        entry_atr = self._get_entry_atr_pct(pair, trade)
        if entry_atr is None:
            return None
        target_stop = max(-0.06, min(-0.006, -self.sl_atr_mult * entry_atr))
        return stoploss_from_open(target_stop, current_profit)

    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> str | bool | None:
        entry_atr = self._get_entry_atr_pct(pair, trade)
        if entry_atr is not None:
            tp_target = min(0.12, max(0.012, self.tp_atr_mult * entry_atr))
            if current_profit >= tp_target:
                return f"micro_sweep_tp_{self.tp_atr_mult:.1f}x"
        held_hours = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if held_hours >= self.time_stop_hours:
            return f"time_stop_{int(self.time_stop_hours)}h"
        return None

    def _fetch_json(self, env_key: str, default_url: str) -> dict | None:
        url = os.getenv(env_key, default_url)
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                return json.loads(resp.read().decode("utf-8")) if resp.status == 200 else None
        except Exception as exc:
            logger.warning("Fail-closed: %s недоступен (%s)", env_key, type(exc).__name__)
            return None

    def _last_closed_1h_candle_ts(self, pair: str) -> datetime | None:
        if not self.dp:
            return None
        try:
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if df is None or df.empty:
                return None
            c_open = pd.to_datetime(df["date"].iloc[-1], utc=True, errors="coerce")
            return None if pd.isna(c_open) else (c_open + pd.Timedelta(hours=1)).to_pydatetime()
        except Exception:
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
        if not self.dp or self.dp.runmode not in (RunMode.DRY_RUN, RunMode.LIVE):
            return True

        ts_utc = current_time.astimezone(timezone.utc) if current_time.tzinfo else current_time.replace(tzinfo=timezone.utc)
        runtime = self._fetch_json("TRADEAI_SETTINGS_URL", "http://backend:8000/api/v1/settings")
        risk_ctx = self._fetch_json("TRADEAI_RISK_CONTEXT_URL", "http://backend:8000/api/v1/risk/context")
        open_trades = Trade.get_open_trades()
        actual_wl = list(self.config.get("exchange", {}).get("pair_whitelist", []))
        if hasattr(self.dp, "current_whitelist"):
            try:
                wl = self.dp.current_whitelist()
                if wl:
                    actual_wl = list(wl)
            except Exception:
                pass

        effective_amount = amount
        if isinstance(risk_ctx, dict):
            inst = (risk_ctx.get("instruments") or {}).get(pair)
            if isinstance(inst, dict) and isinstance(inst.get("amount_step"), (int, float)) and inst["amount_step"] > 0:
                effective_amount = round_down_to_step(amount, float(inst["amount_step"]))

        wallets = None
        wallets_obj = getattr(self, "wallets", None)
        if wallets_obj is not None and hasattr(wallets_obj, "get_all_balances"):
            try:
                wallets = {
                    str(cur).upper(): {"free": float(b.free), "used": float(b.used), "balance": float(b.total)}
                    for cur, b in wallets_obj.get_all_balances().items()
                }
            except Exception:
                wallets = None

        serialized_trades = None
        try:
            serialized_trades = [t.to_json() for t in open_trades]
        except Exception:
            serialized_trades = None

        allowed, reasons, ctx_id = evaluate_precomputed_entry_risk(
            pair=pair,
            amount=effective_amount,
            rate=rate,
            now_utc=ts_utc,
            runtime_settings=runtime,
            risk_context=risk_ctx,
            local_wallets=wallets,
            local_trades=serialized_trades,
            local_config=self.config,
            actual_whitelist=actual_wl,
            last_closed_candle_ts=self._last_closed_1h_candle_ts(pair),
        )
        try:
            bind = Trade.session.get_bind()
            if bind is not None:
                record_risk_entry_decision(
                    bind,
                    pair=pair,
                    risk_context_id=ctx_id,
                    checked_at=ts_utc,
                    allowed=allowed,
                    reasons=reasons,
                    entry_tag=entry_tag,
                )
        except Exception:
            pass
        if not allowed:
            logger.warning("Вход по %s заблокирован risk_guard: %s", pair, "; ".join(reasons))
        return allowed
