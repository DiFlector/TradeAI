from __future__ import annotations

import json
import logging
import os
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.enums import RunMode
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, merge_informative_pair, stoploss_from_open
from tradeai_shared.risk_guard import RiskLimits, RiskSnapshot, evaluate_entry_risk

logger = logging.getLogger(__name__)


def _compute_sweep_ctx_series(dataframe: DataFrame) -> pd.Series:
    """Строго каузальный сигнал Liquidity Sweep Pin + контекстный фильтр по закрытым свечам."""
    close = dataframe["close"].astype(float)
    open_ = dataframe["open"].astype(float)
    low = dataframe["low"].astype(float)
    vol = dataframe["volume"].astype(float)

    vol_ma20 = vol.rolling(window=20, min_periods=20).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi14 = 100.0 - (100.0 / (1.0 + rs))

    prev_low_20 = low.shift(1).rolling(window=20, min_periods=20).min()
    is_bull = close > open_
    sweep = is_bull & (low < prev_low_20) & (close > prev_low_20) & (vol > 1.3 * vol_ma20)
    ctx = (vol > 1.2 * vol_ma20) & ((close > ema50) | (rsi14 < 38.0))
    return (sweep & ctx).fillna(False)


class LiquiditySweepBasketStrategy(IStrategy):
    """
    Нативная Freqtrade-стратегия (конфигурация C2: Liquidity Sweep Pin [ctx] + Breadth >= 2 / 3
    по 1d-режиму BTC + адаптивный ATR-тейк 3.0x) для 10 ликвидных спотовых пар OKX
    (4h, max_open_trades=10, по 10% на позицию).
    - Только spot (can_short = False), только закрытые свечи (process_only_new_candles = True).
    - Кросс-рыночный фильтр Breadth: при BTC 1d > EMA200 требуется сигнал минимум на 2 парах;
      при BTC 1d <= EMA200 порог ужесточается до 3 пар (отсекает шум в слабом рынке).
    - Выход: фиксированный на входе ATR-стоп (-1.5 * ATR14), адаптивный ATR-тейк (+3.0 * ATR14)
      в custom_exit и тайм-стоп 96h.
    - В dry-run подключён fail-closed risk_guard (Kill Switch и лимиты из backend).
    """

    INTERFACE_VERSION = 3
    can_short: bool = False
    timeframe: str = "4h"
    process_only_new_candles: bool = True
    startup_candle_count: int = 200

    # Управление тейк-профитом ведётся адаптивно через ATR в custom_exit (use_exit_signal = True)
    minimal_roi: dict[str, float] = {"0": 100.0}
    stoploss: float = -0.10
    use_custom_stoploss: bool = True
    use_exit_signal: bool = True
    exit_profit_only: bool = False

    tp_atr_mult: float = 3.0
    sl_atr_mult: float = 1.5
    time_stop_hours: float = 96.0

    def informative_pairs(self):
        return [("BTC/USDT", "1d")]

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        close = dataframe["close"].astype(float)
        high = dataframe["high"].astype(float)
        low = dataframe["low"].astype(float)
        vol = dataframe["volume"].astype(float)

        prev_close = close.shift(1)
        tr = pd.concat(
            [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        dataframe["atr14"] = tr.rolling(window=14, min_periods=14).mean()
        dataframe["atr_pct"] = dataframe["atr14"] / close.replace(0.0, np.nan)
        dataframe["vol_ma20"] = vol.rolling(window=20, min_periods=20).mean()
        dataframe["ema50"] = close.ewm(span=50, adjust=False).mean()

        delta = close.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
        rs = gain / loss.replace(0.0, np.nan)
        dataframe["rsi14"] = 100.0 - (100.0 / (1.0 + rs))

        dataframe["sweep_ctx"] = _compute_sweep_ctx_series(dataframe).astype(int)

        # Кросс-рыночный подсчёт широты сигнала (Breadth) строго по совпадающим закрытым свечам `date`
        breadth = dataframe["sweep_ctx"].copy()
        current_pair = metadata.get("pair", "")
        whitelist = self.dp.current_whitelist() if self.dp else []
        for other_pair in whitelist:
            if other_pair == current_pair:
                continue
            other_df = self.dp.get_pair_dataframe(pair=other_pair, timeframe=self.timeframe)
            if other_df is None or other_df.empty:
                continue
            other_sig = pd.DataFrame(
                {
                    "date": other_df["date"],
                    "_other_sig": _compute_sweep_ctx_series(other_df).astype(int),
                }
            )
            aligned = (
                dataframe[["date"]]
                .merge(other_sig, on="date", how="left")["_other_sig"]
                .fillna(0)
                .astype(int)
            )
            breadth = breadth + aligned.to_numpy()

        dataframe["sweep_breadth"] = breadth
        n_pairs = max(1, len(whitelist))
        dataframe["min_breadth_req"] = min(2, n_pairs)

        # Старший 1d режим по BTC/USDT (merge_informative_pair сдвигает 1d свечи без lookahead)
        dataframe["btc_1d_bull_200"] = 1
        if self.dp:
            btc_1d = self.dp.get_pair_dataframe(pair="BTC/USDT", timeframe="1d")
            if btc_1d is not None and not btc_1d.empty:
                btc_1d = btc_1d.copy()
                btc_1d["ema200"] = btc_1d["close"].astype(float).ewm(span=200, adjust=False).mean()
                btc_1d["bull_200"] = (btc_1d["close"].astype(float) > btc_1d["ema200"]).astype(int)
                merged = merge_informative_pair(
                    dataframe,
                    btc_1d[["date", "bull_200"]],
                    self.timeframe,
                    "1d",
                    ffill=True,
                )
                dataframe["btc_1d_bull_200"] = merged["bull_200_1d"].fillna(1).astype(int)

        dataframe["eff_breadth_req"] = np.where(
            dataframe["btc_1d_bull_200"] == 1,
            dataframe["min_breadth_req"],
            np.minimum(n_pairs, dataframe["min_breadth_req"] + 1),
        )
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (dataframe["sweep_ctx"] == 1)
            & (dataframe["sweep_breadth"] >= dataframe["eff_breadth_req"])
            & (dataframe["atr_pct"] > 0),
            "enter_long",
        ] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe

    def _get_entry_atr_pct(self, pair: str, trade: Trade) -> float | None:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None
        open_dt = pd.Timestamp(trade.open_date_utc)
        if df["date"].dt.tz is not None and open_dt.tzinfo is None:
            open_dt = open_dt.tz_localize("UTC")
        elif df["date"].dt.tz is None and open_dt.tzinfo is not None:
            open_dt = open_dt.tz_convert("UTC").tz_localize(None)
        past = df.loc[df["date"] <= open_dt]
        val = float(past["atr_pct"].iloc[-1]) if not past.empty else float(df["atr_pct"].iloc[-1])
        if not np.isfinite(val) or val <= 0:
            return None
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
        target_stop_from_open = max(-0.10, min(-0.02, -self.sl_atr_mult * entry_atr))
        return stoploss_from_open(target_stop_from_open, current_profit)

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
            tp_target = min(0.25, max(0.025, self.tp_atr_mult * entry_atr))
            if current_profit >= tp_target:
                return f"atr_tp_{self.tp_atr_mult:.1f}x"

        held_hours = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if held_hours >= self.time_stop_hours:
            return "time_stop_96h"
        return None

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
        if self.dp and self.dp.runmode not in (RunMode.DRY_RUN, RunMode.LIVE):
            return True

        runtime = self._fetch_runtime_settings()
        if runtime is None:
            return False

        limits = RiskLimits(
            allowed_pairs=frozenset(self.config.get("exchange", {}).get("pair_whitelist", [])),
            max_order_quote=150.0,
            max_total_exposure_quote=1050.0,
            max_open_trades=int(runtime.get("max_open_trades", 10)),
            max_daily_loss_pct=float(runtime.get("max_daily_loss_pct", 3.0)),
            max_drawdown_pct=float(runtime.get("max_drawdown_pct", 10.0)),
        )
        ts_utc = (
            current_time.astimezone(timezone.utc)
            if current_time.tzinfo
            else current_time.replace(tzinfo=timezone.utc)
        )
        snapshot = RiskSnapshot(
            pair=pair,
            order_quote=float(amount * rate),
            order_price=float(rate),
            now_utc=ts_utc,
            last_candle_ts=ts_utc,
            kill_switch_active=bool(runtime.get("kill_switch_active", True)),
            entries_enabled=bool(runtime.get("dry_run_entries_enabled", False)),
            state_known=True,
            exchange_healthy=True,
        )
        decision = evaluate_entry_risk(snapshot, limits)
        if not decision.allowed:
            logger.warning("Вход по %s заблокирован risk_guard: %s", pair, "; ".join(decision.reasons))
        return decision.allowed
