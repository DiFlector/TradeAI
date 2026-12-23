from __future__ import annotations

import json
import logging
import os
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd
from freqtrade.enums import RunMode
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, merge_informative_pair, stoploss_from_open
from pandas import DataFrame

from tradeai_shared.entry_risk_evaluator import (
    evaluate_precomputed_entry_risk,
    record_risk_entry_decision,
)
from tradeai_shared.risk_guard import RiskLimits, RiskSnapshot, evaluate_entry_risk, round_down_to_step

logger = logging.getLogger(__name__)

DONCHIAN_TOP10_PAIRS: frozenset[str] = frozenset(
    {
        "BTC/USDT",
        "ETH/USDT",
        "SOL/USDT",
        "XRP/USDT",
        "DOGE/USDT",
        "ADA/USDT",
        "LINK/USDT",
        "AVAX/USDT",
        "LTC/USDT",
        "SUI/USDT",
    }
)


def _compute_sweep_ctx_series(df: DataFrame) -> pd.Series:
    """Строго каузальный сигнал Liquidity Sweep Pin + контекстный фильтр по закрытым свечам."""
    o = df["open"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].astype(float)

    vol_ma20 = v.rolling(window=20, min_periods=20).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi14 = 100.0 - (100.0 / (1.0 + rs))

    prev_low_20 = l.shift(1).rolling(window=20, min_periods=20).min()
    is_bull = c > o
    sweep = is_bull & (l < prev_low_20) & (c > prev_low_20) & (v > 1.3 * vol_ma20)
    ctx = (v > 1.2 * vol_ma20) & ((c > ema50) | (rsi14 < 38.0))
    return (sweep & ctx).fillna(False)


def _valid_4h_history(df: DataFrame) -> pd.Series:
    """Только непрерывные, неповторяющиеся и корректные 4h свечи с прогревом."""
    dates = pd.to_datetime(df["date"], utc=True, errors="coerce")
    ohlc = df[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
    row_ok = (
        np.isfinite(ohlc).all(axis=1)
        & (ohlc[["open", "high", "low", "close"]] > 0).all(axis=1)
        & (ohlc["volume"] >= 0)
        & (ohlc["high"] >= ohlc[["open", "low", "close"]].max(axis=1))
        & (ohlc["low"] <= ohlc[["open", "high", "close"]].min(axis=1))
        & dates.notna()
        & ~dates.duplicated(keep=False)
    )
    contiguous = dates.diff().eq(pd.Timedelta(hours=4))
    return row_ok.rolling(21, min_periods=21).sum().eq(21) & contiguous.rolling(20, min_periods=20).sum().eq(20)


def _entry_sleeve(tag: str | None) -> str | None:
    """AI-сигналы используют те же лимиты и выходы, что и sweep."""
    if tag in (None, "", "sweep_4h") or (isinstance(tag, str) and tag.startswith("ai_") and tag[3:].isdigit()):
        return "sweep_4h"
    return "donchian_4h" if tag == "donchian_4h" else None


class DualRegimeBasketStrategy(IStrategy):
    """
    Связка C4 (только Spot, без плеча и шорта):
    - Рукав 1 (`sweep_4h`, до 50% капитала = 10 слотов × 50 USDT):
      контртрендовый Liquidity Sweep Pin на 4h по 20 парам Bybit с кросс-рыночным Breadth >= 3
      (и >= 4 при медвежьем 1d-режиме BTC). Выход: TP 3.0x ATR, SL 1.5x ATR, time_stop 96h.
    - Рукав 2 (`donchian_4h`, до 50% капитала = 10 слотов × 50 USDT):
      трендовый пробой Donchian 40 на 4h по топ-10 парам строго при BTC 1d > EMA200.
      Выход: TP 4.0x ATR, SL 2.0x ATR, time_stop 120h.
    """

    INTERFACE_VERSION = 3
    can_short: bool = False
    timeframe: str = "4h"
    process_only_new_candles: bool = True
    startup_candle_count: int = 200

    minimal_roi: dict[str, float] = {"0": 100.0}
    stoploss: float = -0.12
    use_custom_stoploss: bool = True
    use_exit_signal: bool = True
    exit_profit_only: bool = False

    # Параметры рукава 1 (sweep_4h)
    sweep_tp_atr_mult: float = 3.0
    sweep_sl_atr_mult: float = 1.5
    sweep_time_stop_hours: float = 96.0
    sweep_max_slots: int = 10

    # Параметры рукава 2 (donchian_4h)
    donchian_tp_atr_mult: float = 4.0
    donchian_sl_atr_mult: float = 2.0
    donchian_time_stop_hours: float = 120.0
    donchian_max_slots: int = 10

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
        dataframe["vol_ratio"] = vol / dataframe["vol_ma20"].replace(0.0, np.nan)
        dataframe["ema50"] = close.ewm(span=50, adjust=False).mean()

        delta = close.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
        rs = gain / loss.replace(0.0, np.nan)
        dataframe["rsi14"] = 100.0 - (100.0 / (1.0 + rs))

        # Строго каузальный пробой Donchian 40 (только предыдущие 40 закрытых свечей)
        dataframe["donch_high40"] = high.shift(1).rolling(window=40, min_periods=40).max()
        current_pair = metadata.get("pair", "")
        is_top10 = current_pair in DONCHIAN_TOP10_PAIRS
        dataframe["donch_sig"] = (
            ((close > dataframe["donch_high40"]) & (dataframe["vol_ratio"] >= 1.1)).astype(int)
            if is_top10
            else 0
        )

        # Строго каузальный сигнал Liquidity Sweep + кросс-рыночная широта по совпадающим `date`
        dataframe["sweep_ctx"] = _compute_sweep_ctx_series(dataframe).astype(int)
        breadth = dataframe["sweep_ctx"].copy()
        whitelist = self.dp.current_whitelist() if self.dp else []
        breadth_complete = _valid_4h_history(dataframe) & (current_pair in whitelist)
        for other_pair in whitelist:
            if other_pair == current_pair:
                continue
            other_df = self.dp.get_pair_dataframe(pair=other_pair, timeframe=self.timeframe)
            if other_df is None or other_df.empty:
                breadth_complete &= False
                continue
            other_sig = pd.DataFrame(
                {
                    "date": other_df["date"],
                    "_other_sig": _compute_sweep_ctx_series(other_df).astype(int),
                    "_other_valid": _valid_4h_history(other_df),
                }
            ).drop_duplicates(subset="date", keep=False)
            aligned = (
                dataframe[["date"]]
                .merge(other_sig, on="date", how="left", sort=False)
            )
            breadth = breadth + aligned["_other_sig"].fillna(0).astype(int).to_numpy()
            breadth_complete &= aligned["_other_valid"].fillna(False).to_numpy(dtype=bool)

        dataframe["sweep_breadth"] = breadth
        dataframe["breadth_complete"] = breadth_complete
        n_pairs = max(1, len(whitelist))
        base_breadth = 3 if n_pairs >= 15 else min(2, n_pairs)
        dataframe["min_breadth_req"] = base_breadth

        # Старший 1d режим BTC/USDT (merge_informative_pair сдвигает 1d свечи без lookahead)
        dataframe["btc_1d_bull_200"] = np.nan
        if self.dp:
            btc_1d = self.dp.get_pair_dataframe(pair="BTC/USDT", timeframe="1d")
            if btc_1d is not None and not btc_1d.empty:
                btc_1d = btc_1d.copy()
                btc_1d["date"] = pd.to_datetime(btc_1d["date"], utc=True, errors="coerce")
                btc_1d = btc_1d.sort_values("date").drop_duplicates(subset="date", keep=False)
                daily_close = pd.to_numeric(btc_1d["close"], errors="coerce")
                valid_daily = np.isfinite(daily_close) & (daily_close > 0)
                continuous = btc_1d["date"].diff().eq(pd.Timedelta(days=1))
                ready = valid_daily.rolling(200, min_periods=200).sum().eq(200) & continuous.rolling(199, min_periods=199).sum().eq(199)
                btc_1d["ema200"] = daily_close.ewm(span=200, adjust=False, min_periods=200).mean()
                btc_1d["bull_200"] = np.where(ready, (daily_close > btc_1d["ema200"]).astype(int), np.nan)
                merged = merge_informative_pair(
                    dataframe,
                    btc_1d[["date", "bull_200"]],
                    self.timeframe,
                    "1d",
                    ffill=True,
                )
                age = (pd.to_datetime(dataframe["date"], utc=True) + pd.Timedelta(hours=4)) - (pd.to_datetime(merged["date_1d"], utc=True) + pd.Timedelta(days=1))
                dataframe["btc_1d_bull_200"] = merged["bull_200_1d"].where(age.ge(pd.Timedelta(0)) & age.lt(pd.Timedelta(days=1)))

        dataframe["eff_breadth_req"] = np.where(
            dataframe["btc_1d_bull_200"] == 1,
            dataframe["min_breadth_req"],
            np.minimum(n_pairs, dataframe["min_breadth_req"] + 1),
        )
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Рукав 1: контртрендовый Liquidity Sweep (приоритетный, если оба сигнала совпали)
        sweep_cond = (
            (dataframe["sweep_ctx"] == 1)
            & (dataframe["breadth_complete"] == True)
            & dataframe["btc_1d_bull_200"].notna()
            & (dataframe["sweep_breadth"] >= dataframe["eff_breadth_req"])
            & (dataframe["atr_pct"] > 0)
        )
        dataframe.loc[sweep_cond, ["enter_long", "enter_tag"]] = (1, "sweep_4h")

        # Рукав 2: трендовый Donchian 40 строго при бычьем 1d-режиме BTC
        donch_cond = (
            (~sweep_cond)
            & (dataframe["donch_sig"] == 1)
            & (dataframe["btc_1d_bull_200"] == 1)
            & (dataframe["atr_pct"] > 0)
        )
        dataframe.loc[donch_cond, ["enter_long", "enter_tag"]] = (1, "donchian_4h")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe

    def _get_entry_atr_pct(self, pair: str, trade: Trade) -> float | None:
        cached = trade.get_custom_data("entry_atr_pct")
        if cached is not None:
            try:
                value = float(cached)
                return value if np.isfinite(value) and value > 0 else None
            except (TypeError, ValueError):
                return None
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None
        open_dt = pd.to_datetime(trade.open_date_utc, utc=True)
        signal_start = open_dt.floor("4h") - pd.Timedelta(hours=4)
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
        if trade.enter_tag == "donchian_4h":
            target_stop = max(-0.12, min(-0.025, -self.donchian_sl_atr_mult * entry_atr))
        else:
            target_stop = max(-0.10, min(-0.02, -self.sweep_sl_atr_mult * entry_atr))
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
        is_donch = trade.enter_tag == "donchian_4h"

        if entry_atr is not None:
            if is_donch:
                tp_target = min(0.30, max(0.03, self.donchian_tp_atr_mult * entry_atr))
                if current_profit >= tp_target:
                    return f"donch_tp_{self.donchian_tp_atr_mult:.1f}x"
            else:
                tp_target = min(0.25, max(0.025, self.sweep_tp_atr_mult * entry_atr))
                if current_profit >= tp_target:
                    return f"sweep_tp_{self.sweep_tp_atr_mult:.1f}x"

        held_hours = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        limit_h = self.donchian_time_stop_hours if is_donch else self.sweep_time_stop_hours
        if held_hours >= limit_h:
            return f"time_stop_{int(limit_h)}h"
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

    def _fetch_risk_context(self) -> dict | None:
        url = os.getenv("TRADEAI_RISK_CONTEXT_URL", "http://backend:8000/api/v1/risk/context")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status != 200:
                    return None
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            logger.warning("Fail-closed: не удалось получить risk_context (%s)", type(exc).__name__)
            return None

    def _local_wallets_for_fingerprint(self) -> dict[str, dict[str, float]] | None:
        wallets_obj = getattr(self, "wallets", None)
        if wallets_obj is None or not hasattr(wallets_obj, "get_all_balances"):
            return None
        try:
            raw = wallets_obj.get_all_balances()
            out: dict[str, dict[str, float]] = {}
            for currency, bal in raw.items():
                out[str(currency).upper()] = {
                    "free": float(bal.free),
                    "used": float(bal.used),
                    "balance": float(bal.total),
                }
            return out
        except Exception:
            return None

    @staticmethod
    def _executable_order_amount(pair: str, amount: float, risk_ctx: dict | None) -> float:
        """Округляет расчётный объём вниз до биржевого amount_step аналогично исполнению Freqtrade."""
        if not isinstance(risk_ctx, dict):
            return amount
        instruments = risk_ctx.get("instruments")
        inst = instruments.get(pair) if isinstance(instruments, dict) else None
        raw_step = inst.get("amount_step") if isinstance(inst, dict) else None
        if raw_step is None or isinstance(raw_step, bool):
            return amount
        try:
            step = Decimal(str(raw_step))
        except (InvalidOperation, ValueError):
            return amount
        if not step.is_finite() or step <= 0:
            return amount
        return round_down_to_step(amount, float(step))

    @staticmethod
    def _local_trades_for_fingerprint(open_trades: list) -> list[dict] | None:
        try:
            serialized: list[dict] = []
            for t in open_trades:
                if hasattr(t, "to_json"):
                    serialized.append(t.to_json())
                else:
                    return None
            return serialized
        except Exception:
            return None

    def _last_closed_4h_candle_ts(self, pair: str) -> datetime | None:
        if not self.dp:
            return None
        try:
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if df is None or df.empty:
                return None
            candle_open = pd.to_datetime(df["date"].iloc[-1], utc=True, errors="coerce")
            if pd.isna(candle_open):
                return None
            return (candle_open + pd.Timedelta(hours=4)).to_pydatetime()
        except Exception:
            return None

    def _record_entry_decision(
        self,
        *,
        pair: str,
        risk_context_id: int | None,
        checked_at: datetime,
        allowed: bool,
        reasons: list[str],
        entry_tag: str | None,
    ) -> None:
        try:
            bind = Trade.session.get_bind()
            if bind is not None:
                record_risk_entry_decision(
                    bind,
                    pair=pair,
                    risk_context_id=risk_context_id,
                    checked_at=checked_at,
                    allowed=allowed,
                    reasons=reasons,
                    entry_tag=entry_tag,
                )
        except Exception:
            pass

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

        # Жёсткое разделение слотов 50/50 между рукавами sweep_4h и donchian_4h
        open_trades = Trade.get_open_trades()
        tag = _entry_sleeve(entry_tag)
        sleeves = [_entry_sleeve(t.enter_tag) for t in open_trades]
        if tag is None or any(sleeve is None for sleeve in sleeves):
            logger.warning("Вход %s заблокирован: неизвестный торговый рукав.", pair)
            return False
        tag_open = sleeves.count(tag)
        max_for_tag = self.donchian_max_slots if tag == "donchian_4h" else self.sweep_max_slots
        if tag_open >= max_for_tag:
            return False

        if self.dp and self.dp.runmode not in (RunMode.DRY_RUN, RunMode.LIVE):
            return True

        ts_utc = (
            current_time.astimezone(timezone.utc)
            if current_time.tzinfo
            else current_time.replace(tzinfo=timezone.utc)
        )
        runtime = self._fetch_runtime_settings()
        risk_ctx = self._fetch_risk_context()
        actual_wl = list(self.config.get("exchange", {}).get("pair_whitelist", []))
        if self.dp and hasattr(self.dp, "current_whitelist"):
            try:
                wl = self.dp.current_whitelist()
                if wl:
                    actual_wl = list(wl)
            except Exception:
                pass

        effective_amount = self._executable_order_amount(pair, amount, risk_ctx)

        allowed, reasons, ctx_id = evaluate_precomputed_entry_risk(
            pair=pair,
            amount=effective_amount,
            rate=rate,
            now_utc=ts_utc,
            runtime_settings=runtime,
            risk_context=risk_ctx,
            local_wallets=self._local_wallets_for_fingerprint(),
            local_trades=self._local_trades_for_fingerprint(open_trades),
            local_config=self.config,
            actual_whitelist=actual_wl,
            last_closed_candle_ts=self._last_closed_4h_candle_ts(pair),
        )
        self._record_entry_decision(
            pair=pair,
            risk_context_id=ctx_id,
            checked_at=ts_utc,
            allowed=allowed,
            reasons=reasons,
            entry_tag=entry_tag,
        )
        if not allowed:
            logger.warning("Вход по %s (%s) заблокирован risk_guard: %s", pair, tag, "; ".join(reasons))
        return allowed
