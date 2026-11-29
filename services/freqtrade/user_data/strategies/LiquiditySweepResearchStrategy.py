from __future__ import annotations

import math
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.enums import RunMode
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, merge_informative_pair, stoploss_from_open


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


class LiquiditySweepResearchStrategy(IStrategy):
    """
    Исследовательская стратегия для систематической проверки 5 гипотез улучшения
    LiquiditySweepBasketStrategy в официальном движке Freqtrade (только backtesting!).
    Управляется переменными окружения RES_*; в DRY_RUN / LIVE всегда блокирует входы.
    """

    INTERFACE_VERSION = 3
    can_short: bool = False
    timeframe: str = "4h"
    process_only_new_candles: bool = True
    startup_candle_count: int = 200

    stoploss: float = -0.10
    use_custom_stoploss: bool = True
    use_exit_signal: bool = True
    exit_profit_only: bool = False

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.exit_mode: str = os.getenv("RES_EXIT_MODE", "baseline")
        self.tp_atr_mult: float = float(os.getenv("RES_TP_ATR_MULT", "3.0"))
        self.sl_atr_mult: float = float(os.getenv("RES_SL_ATR_MULT", "1.5"))
        self.be_atr_mult: float = float(os.getenv("RES_BE_ATR_MULT", "1.5"))
        self.trail_atr_mult: float = float(os.getenv("RES_TRAIL_ATR_MULT", "1.2"))
        self.time_stop_hours: float = float(os.getenv("RES_TIME_STOP_H", "96"))

        self.sizing_mode: str = os.getenv("RES_SIZING_MODE", "fixed")
        self.risk_per_trade_pct: float = float(os.getenv("RES_RISK_PCT", "0.0075"))
        self.max_stake_pct: float = float(os.getenv("RES_MAX_STAKE_PCT", "0.18"))

        self.regime_1d: str = os.getenv("RES_REGIME_1D", "off")
        self.trend_setup: str = os.getenv("RES_TREND_SETUP", "off")
        self.breadth_mode: str = os.getenv("RES_BREADTH_MODE", "fixed2")

        if self.exit_mode == "baseline":
            self.minimal_roi = {"0": 0.06, "1440": 0.04, "2880": 0.02}
        else:
            # Отключаем фиксированный ROI, чтобы управление выходом шло через ATR custom_exit
            self.minimal_roi = {"0": 100.0}

    def informative_pairs(self):
        if self.regime_1d != "off" or self.trend_setup != "off":
            return [("BTC/USDT", "1d")]
        return []

    def _resolve_min_breadth(self, n_pairs: int) -> int:
        if self.breadth_mode == "fixed2":
            return min(2, max(1, n_pairs))
        if self.breadth_mode == "fixed3":
            return min(3, max(1, n_pairs))
        if self.breadth_mode == "fixed4":
            return min(4, max(1, n_pairs))
        if self.breadth_mode == "pct20":
            return min(n_pairs, max(2, int(math.ceil(0.20 * n_pairs))))
        return min(2, max(1, n_pairs))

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
        dataframe["donchian_high_20"] = high.shift(1).rolling(window=20, min_periods=20).max()
        dataframe["donchian_low_10"] = low.shift(1).rolling(window=10, min_periods=10).min()

        delta = close.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
        rs = gain / loss.replace(0.0, np.nan)
        dataframe["rsi14"] = 100.0 - (100.0 / (1.0 + rs))

        dataframe["sweep_ctx"] = _compute_sweep_ctx_series(dataframe).astype(int)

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
        dataframe["min_breadth_req"] = self._resolve_min_breadth(len(whitelist))

        # Старший 1d режим по BTC/USDT (merge_informative_pair гарантирует отсутствие lookahead)
        dataframe["btc_1d_bull_200"] = 1
        dataframe["btc_1d_bull_50"] = 1
        if (self.regime_1d != "off" or self.trend_setup != "off") and self.dp:
            btc_1d = self.dp.get_pair_dataframe(pair="BTC/USDT", timeframe="1d")
            if btc_1d is not None and not btc_1d.empty:
                btc_1d = btc_1d.copy()
                btc_1d["ema50"] = btc_1d["close"].astype(float).ewm(span=50, adjust=False).mean()
                btc_1d["ema200"] = btc_1d["close"].astype(float).ewm(span=200, adjust=False).mean()
                btc_1d["bull_50"] = (btc_1d["close"].astype(float) > btc_1d["ema50"]).astype(int)
                btc_1d["bull_200"] = (btc_1d["close"].astype(float) > btc_1d["ema200"]).astype(int)
                merged = merge_informative_pair(
                    dataframe,
                    btc_1d[["date", "bull_50", "bull_200"]],
                    self.timeframe,
                    "1d",
                    ffill=True,
                )
                dataframe["btc_1d_bull_50"] = merged["bull_50_1d"].fillna(1).astype(int)
                dataframe["btc_1d_bull_200"] = merged["bull_200_1d"].fillna(1).astype(int)

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        sweep_cond = (
            (dataframe["sweep_ctx"] == 1)
            & (dataframe["sweep_breadth"] >= dataframe["min_breadth_req"])
            & (dataframe["atr_pct"] > 0)
        )

        if self.regime_1d == "btc_ema200_filter":
            sweep_cond = sweep_cond & (dataframe["btc_1d_bull_200"] == 1)
        elif self.regime_1d == "btc_ema50_filter":
            sweep_cond = sweep_cond & (dataframe["btc_1d_bull_50"] == 1)
        elif self.regime_1d == "btc_ema200_strict_breadth":
            # При медвежьем BTC 1d требуем более широкий разворот (+1 к порогу Breadth)
            req_b = np.where(
                dataframe["btc_1d_bull_200"] == 1,
                dataframe["min_breadth_req"],
                dataframe["min_breadth_req"] + 1,
            )
            sweep_cond = (
                (dataframe["sweep_ctx"] == 1)
                & (dataframe["sweep_breadth"] >= req_b)
                & (dataframe["atr_pct"] > 0)
            )

        dataframe.loc[sweep_cond, ["enter_long", "enter_tag"]] = (1, "sweep")

        if self.trend_setup == "donchian_20":
            trend_cond = (
                (dataframe["close"] > dataframe["donchian_high_20"])
                & (dataframe["volume"] > 1.3 * dataframe["vol_ma20"])
                & (dataframe["close"] > dataframe["ema50"])
                & (dataframe["btc_1d_bull_50"] == 1)
                & (dataframe["atr_pct"] > 0)
                & (dataframe["enter_long"].fillna(0) == 0)
            )
            dataframe.loc[trend_cond, ["enter_long", "enter_tag"]] = (1, "donchian20")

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

    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: float | None,
        max_stake: float,
        leverage: float,
        entry_tag: str | None,
        side: str,
        **kwargs,
    ) -> float:
        stake = proposed_stake
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)

        if self.sizing_mode == "inv_atr" and not df.empty:
            atr_pct = float(df["atr_pct"].iloc[-1])
            if np.isfinite(atr_pct) and atr_pct > 0:
                stop_dist = min(0.10, max(0.02, self.sl_atr_mult * atr_pct))
                total_wallet = self.wallets.get_total(self.config["stake_currency"]) if self.wallets else 1000.0
                target_stake = (total_wallet * self.risk_per_trade_pct) / stop_dist
                cap_stake = total_wallet * self.max_stake_pct
                stake = min(target_stake, cap_stake, max_stake)

        if self.regime_1d == "btc_ema200_half" and not df.empty:
            if int(df["btc_1d_bull_200"].iloc[-1]) == 0:
                stake *= 0.5
        elif self.regime_1d == "btc_ema50_half" and not df.empty:
            if int(df["btc_1d_bull_50"].iloc[-1]) == 0:
                stake *= 0.5

        if min_stake is not None:
            stake = max(stake, min_stake)
        return float(min(stake, max_stake))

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

        base_stop_from_open = max(-0.10, min(-0.02, -self.sl_atr_mult * entry_atr))

        if self.exit_mode == "atr_tp_be":
            if current_profit >= self.be_atr_mult * entry_atr:
                # Перенос стопа в безубыток (+0.25% на покрытие комиссий)
                return stoploss_from_open(0.0025, current_profit)
        elif self.exit_mode == "atr_trailing":
            if current_profit >= self.be_atr_mult * entry_atr:
                # Подтягиваем стоп на trail_atr_mult * ATR ниже текущей цены
                trail_dist = min(0.08, max(0.015, self.trail_atr_mult * entry_atr))
                return trail_dist

        return stoploss_from_open(base_stop_from_open, current_profit)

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
        if self.exit_mode in ("atr_tp", "atr_tp_be") and entry_atr is not None:
            tp_target = min(0.25, max(0.025, self.tp_atr_mult * entry_atr))
            if current_profit >= tp_target:
                return f"atr_tp_{self.tp_atr_mult:.1f}x"

        held_hours = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if held_hours >= self.time_stop_hours:
            return f"time_stop_{int(self.time_stop_hours)}h"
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
        # Исследовательская стратегия: разрешена только вне DRY_RUN / LIVE
        if side != "long":
            return False
        if self.dp and self.dp.runmode in (RunMode.DRY_RUN, RunMode.LIVE):
            return False
        return True
