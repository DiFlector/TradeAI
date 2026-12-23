from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from freqtrade.enums import RunMode
from freqtrade.persistence import Trade
from freqtrade.strategy import stoploss_from_open
from pandas import DataFrame
from sqlalchemy import text

from DualRegimeBasketStrategy import DualRegimeBasketStrategy, _valid_4h_history
from tradeai_shared.entry_liquidity import evaluate_ai_entry_liquidity
from tradeai_shared.entry_risk_evaluator import (
    evaluate_precomputed_entry_risk,
    reconcile_ai_signal_claims,
)
from tradeai_shared.news_event_policy import NEWS_EVENT_MODEL, NEWS_EVENT_VERSION
from tradeai_shared.risk_valuation import evaluate_execution_risk_reward
from tradeai_shared.sleeve_policy import (
    MIN_SAFE_BYBIT_STAKE_USDT,
    SLEEVE_BY_KEY,
    SLEEVE_KEYS,
    is_ai_direct_tag,
    sleeve_from_tag,
)

logger = logging.getLogger(__name__)


def is_trend_entry_tag(tag: str | None) -> bool:
    return tag in {
        "donchian_4h",
        "s1_donchian_4h",
        "s2_donchian_4h",
        "s3_donchian_4h",
        "s4_donchian_4h",
        "s4_bull_4h",
    }


def _compute_bull_candles_causal(df: DataFrame) -> pd.Series:
    """Строго каузальные бычьи разворотные свечи: Hammer, Bullish Engulfing, Morning Star."""
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    body = (c - o).abs()
    rng = (h - l).replace(0.0, np.nan)
    upper_wick = h - pd.concat([o, c], axis=1).max(axis=1)
    lower_wick = pd.concat([o, c], axis=1).min(axis=1) - l
    is_bull = c > o
    is_bear = c < o

    engulf = (
        is_bear.shift(1, fill_value=False)
        & is_bull
        & (o <= c.shift(1))
        & (c >= o.shift(1))
        & (body > body.shift(1))
        & ((body / rng) > 0.45)
    )
    local_low = l <= l.shift(1).rolling(10, min_periods=10).min() * 1.003
    hammer = (
        local_low
        & ((body / rng) <= 0.32)
        & (lower_wick >= 2.0 * body.clip(lower=1e-9))
        & ((lower_wick / rng) >= 0.55)
        & ((upper_wick / rng) <= 0.20)
        & is_bull
    )
    mid1 = (o.shift(2) + c.shift(2)) / 2.0
    morning_star = (
        is_bear.shift(2, fill_value=False)
        & ((body.shift(2) / rng.shift(2)) > 0.5)
        & ((body.shift(1) / rng.shift(1)) < 0.35)
        & is_bull
        & (c > mid1)
        & ((body / rng) > 0.45)
    )
    return (engulf | hammer | morning_star).fillna(False)


class MultiSleeveDryRunStrategy(DualRegimeBasketStrategy):
    """
    Мульти-стратегия (5 изолированных рукавов, строго Bybit Spot, dry-run, единый исполнитель Freqtrade):
    - s1_liq5m_softshock      (20%, 4 слота): оборот >= 5M USDT + мягкий пост-шок S4
    - s2_tiered_2m5m_softshock(20%, 4 слота): ярусный L7 (sweep >= 2M, donchian >= 5M) + мягкий пост-шок S4
    - s3_confluence_softshock (20%, 4 слота): Confluence >= 4 + AI delta (+1/0/-1) + S4 + Qwen veto
    - s4_top10m_softshock     (20%, 4 слота): консервативный топ ликвидности (>= 10M USDT) + S4
    - s5_ai_direct            (20%, 2 слота): наблюдательный рукав прямых AI BUY (режим hybrid)
    """

    min_net_execution_rr: float = 1.65
    news_poll_interval_secs: float = 30.0
    signal_poll_interval_secs: float = 30.0
    min_safe_stake_usdt: float = MIN_SAFE_BYBIT_STAKE_USDT

    def _reconcile_ai_claims(self, current_time: datetime) -> None:
        """Сверяет claimed AI-сигналы с фактическими сделками dry-run."""
        try:
            all_trades = Trade.get_trades_proxy()
            by_tag = {
                str(t.enter_tag): int(t.id)
                for t in all_trades
                if is_ai_direct_tag(getattr(t, "enter_tag", None))
            }
            reconcile_ai_signal_claims(
                Trade.session.get_bind(),
                trades_by_tag=by_tag,
                now_utc=current_time,
            )
        except Exception as exc:
            logger.debug("Сверка ai_signal_consumptions пропущена (%s)", type(exc).__name__)

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        if not (self.dp and self.dp.runmode == RunMode.DRY_RUN):
            return

        runtime = self._fetch_runtime_settings()
        ai_mode = runtime.get("ai_signal_mode") if isinstance(runtime, dict) else None
        if ai_mode in ("veto", "signal", "confluence", "hybrid"):
            self._refresh_news_exit_cache(current_time)
        else:
            self._news_exit_cache = None

        if ai_mode == "hybrid":
            self._reconcile_ai_claims(current_time)
            signal_ready = False
            try:
                base_url = os.getenv("TRADEAI_RISK_ADMISSION_URL", "http://backend:8000/api/v1/risk/admission")
                with urllib.request.urlopen(base_url, timeout=2.0) as response:
                    admission = json.loads(response.read().decode("utf-8")) if response.status == 200 else None
                signal_ready = (
                    isinstance(admission, dict)
                    and admission.get("state") == "ready"
                    and admission.get("risk_ready") is True
                    and admission.get("kill_switch_active") is False
                    and admission.get("operator_entries_enabled") is True
                )
            except Exception:
                signal_ready = False

            if signal_ready:
                last_poll = getattr(self, "_last_signal_poll_at", None)
                should_poll = (
                    last_poll is None
                    or (current_time - last_poll).total_seconds() >= self.signal_poll_interval_secs
                )
                if should_poll:
                    self.process_only_new_candles = False
                    self._last_signal_poll_at = current_time
                else:
                    self.process_only_new_candles = True
            else:
                self.process_only_new_candles = True
                self._last_signal_poll_at = None
        else:
            self.process_only_new_candles = True
            self._last_signal_poll_at = None

    def _refresh_news_exit_cache(self, current_time: datetime) -> None:
        config = getattr(self, "config", {})
        if (
            not isinstance(config, dict)
            or config.get("dry_run") is not True
            or config.get("trading_mode", "spot") != "spot"
            or current_time.tzinfo is None
        ):
            self._news_exit_cache = None
            return
        last = getattr(self, "_last_news_poll_at", None)
        if last is not None and 0 <= (current_time - last).total_seconds() < self.news_poll_interval_secs:
            return
        self._last_news_poll_at = current_time
        self._news_exit_cache = None
        url = os.getenv("TRADEAI_NEWS_RISK_URL", "http://backend:8000/api/v1/news/trade-risk")
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(url, timeout=1.0) as response:
                data = json.loads(response.read(1_000_000).decode("utf-8")) if response.status == 200 else None
            if isinstance(data, dict):
                self._news_exit_cache = data
        except Exception as exc:
            logger.warning("Новостной риск недоступен; сопровождение позиций сохранено (%s)", type(exc).__name__)

    def _fetch_ai_signal_gate(self, pair: str, entry_type: str = "technical") -> dict | None:
        base_url = os.getenv("TRADEAI_AI_GATE_URL", "http://backend:8000/api/v1/ai/gate").rstrip("/")
        slug = pair.replace("/", "-")
        url = f"{base_url}/{slug}?entry_type={entry_type}"
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status != 200:
                    return None
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            logger.warning("Fail-closed: не удалось получить AI gate для %s (%s)", pair, type(exc).__name__)
            return None

    @staticmethod
    def _valid_ai_gate(gate: dict | None, now: datetime, expected_mode: str = "hybrid") -> bool:
        if (
            not isinstance(gate, dict)
            or gate.get("mode") != expected_mode
            or gate.get("allowed") is not True
            or gate.get("signal_triggered") is not True
        ):
            return False
        analysis_id = gate.get("analysis_id")
        if type(analysis_id) is not int or analysis_id <= 0:
            return False
        try:
            created = pd.Timestamp(gate["analysis_created_at"])
            expires = pd.Timestamp(gate["analysis_expires_at"])
            now_utc = pd.to_datetime(now, utc=True)
            spread = float(gate["market_spread_pct"])
            volume = float(gate["market_volume_24h_usdt"])
            return bool(
                created.tzinfo is not None
                and expires.tzinfo is not None
                and created <= now_utc < expires
                and evaluate_ai_entry_liquidity(volume, spread).allowed
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

    def _record_ai_gate_rejection(self, pair: str, gate: dict | None, now: datetime, reason: str) -> None:
        """Фиксирует отказ AI-рукава не чаще одного раза в 15 минут на комбинацию."""
        if (
            not isinstance(gate, dict)
            or gate.get("analysis_action") != "BUY"
            or type(gate.get("analysis_id")) is not int
            or gate["analysis_id"] <= 0
        ):
            return
        recent = getattr(self, "_ai_gate_rejections", None)
        if not isinstance(recent, dict):
            recent = {}
            self._ai_gate_rejections = recent
        key = (pair, gate["analysis_id"], reason)
        previous = recent.get(key)
        if previous is not None and 0 <= (now - previous).total_seconds() < 900:
            return
        if len(recent) >= 500:
            recent.clear()
        recent[key] = now
        self._record_entry_decision(
            pair=pair,
            risk_context_id=None,
            checked_at=now,
            allowed=False,
            reasons=[reason],
            entry_tag=f"ai_{gate['analysis_id']}",
        )

    def _ai_signal_used(self, pair: str, analysis_id: int) -> bool:
        try:
            with Trade.session.get_bind().connect() as conn:
                claimed = conn.execute(
                    text("SELECT 1 FROM freqtrade.ai_signal_consumptions WHERE analysis_id = :id"),
                    {"id": analysis_id},
                ).first()
            if claimed is not None:
                return True
            return any(t.enter_tag == f"ai_{analysis_id}" for t in Trade.get_trades_proxy(pair=pair))
        except Exception:
            logger.warning("Fail-closed: невозможно проверить повтор AI-сигнала для %s", pair)
            return True

    def _claim_ai_signal(self, pair: str, analysis_id: int) -> bool:
        """До отправки заявки атомарно фиксирует единственную попытку по анализу."""
        try:
            with Trade.session.get_bind().begin() as conn:
                row = conn.execute(
                    text(
                        "INSERT INTO freqtrade.ai_signal_consumptions (analysis_id, pair) "
                        "VALUES (:id, :pair) ON CONFLICT DO NOTHING RETURNING analysis_id"
                    ),
                    {"id": analysis_id, "pair": pair},
                ).first()
            return row is not None
        except Exception as exc:
            logger.warning("Fail-closed: не удалось зафиксировать AI-сигнал %s (%s)", analysis_id, type(exc).__name__)
            return False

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
        if is_trend_entry_tag(trade.enter_tag):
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
        is_trend = is_trend_entry_tag(trade.enter_tag)

        if entry_atr is not None:
            if is_trend:
                tp_target = min(0.30, max(0.03, self.donchian_tp_atr_mult * entry_atr))
                if current_profit >= tp_target:
                    return f"trend_tp_{self.donchian_tp_atr_mult:.1f}x"
            else:
                tp_target = min(0.25, max(0.025, self.sweep_tp_atr_mult * entry_atr))
                if current_profit >= tp_target:
                    return f"rev_tp_{self.sweep_tp_atr_mult:.1f}x"

        held_hours = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        limit_h = self.donchian_time_stop_hours if is_trend else self.sweep_time_stop_hours
        if held_hours >= limit_h:
            return f"time_stop_{int(limit_h)}h"

        # Критический структурный выход по подтверждённым новостям Qwen (только dry_run + spot)
        config = getattr(self, "config", {})
        if (
            not self.dp
            or self.dp.runmode != RunMode.DRY_RUN
            or not isinstance(config, dict)
            or config.get("dry_run") is not True
            or config.get("trading_mode", "spot") != "spot"
            or current_time.tzinfo is None
        ):
            return None
        data = getattr(self, "_news_exit_cache", None)
        if not isinstance(data, dict) or data.get("state") != "ready" or not isinstance(data.get("exit_signals"), list):
            return None
        try:
            now = pd.Timestamp(current_time)
            created, expires = pd.Timestamp(data["evaluated_at"]), pd.Timestamp(data["expires_at"])
            opened = pd.Timestamp(trade.open_date_utc)
            if (
                created.tzinfo is None
                or expires.tzinfo is None
                or opened.tzinfo is None
                or not created <= now < expires
                or expires - created > pd.Timedelta(seconds=45)
            ):
                return None
            for signal in data["exit_signals"]:
                if (
                    not isinstance(signal, dict)
                    or signal.get("symbol") != pair
                    or signal.get("model") != NEWS_EVENT_MODEL
                    or signal.get("analysis_version") != NEWS_EVENT_VERSION
                    or type(signal.get("news_id")) is not int
                    or signal["news_id"] <= 0
                    or signal.get("event") not in {"hack", "delisting", "insolvency", "restriction"}
                    or not isinstance(signal.get("evidence_quote"), str)
                    or len(signal["evidence_quote"].strip()) < 8
                ):
                    continue
                published = pd.Timestamp(signal["published_at"])
                received = pd.Timestamp(signal["received_at"])
                assessed = pd.Timestamp(signal["assessed_at"])
                if (
                    published.tzinfo is None
                    or received.tzinfo is None
                    or assessed.tzinfo is None
                    or not max(published, received) <= assessed <= created <= now
                    or assessed <= opened
                    or now - published > pd.Timedelta(hours=6)
                ):
                    continue
                return f"news_qwen_{signal['news_id']}"
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        return None

    def _compute_multisleeve_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)
        if dataframe.empty:
            return dataframe

        o = dataframe["open"].astype(float)
        h = dataframe["high"].astype(float)
        l = dataframe["low"].astype(float)
        c = dataframe["close"].astype(float)
        v = dataframe["volume"].astype(float)

        dataframe["ema20"] = c.ewm(span=20, adjust=False).mean()
        bb_mid = c.rolling(20, min_periods=20).mean()
        bb_std = c.rolling(20, min_periods=20).std(ddof=0)
        dataframe["bb_z"] = (c - bb_mid) / bb_std.replace(0.0, np.nan)
        dataframe["turnover_24h_est"] = (c * v).rolling(6, min_periods=6).sum()
        dataframe["adx14"] = self._compute_adx14(h, l, c, 14)

        rng = (h - l).replace(0.0, np.nan)
        dataframe["lower_wick_ratio"] = ((np.minimum(o, c) - l) / rng).fillna(0.0)
        dataframe["prev_high_20"] = h.shift(1).rolling(20, min_periods=20).max()
        dataframe["bull_candle_pat"] = _compute_bull_candles_causal(dataframe).astype(int)

        # Пост-шоковая память 24ч (6 баров после шока пары или BTC)
        p_ret1 = c.pct_change(1)
        p_ret3 = c.pct_change(3)
        p_shock = ((p_ret1 <= -0.04) | (p_ret3 <= -0.07)) & (dataframe["vol_ratio"] >= 1.5)
        btc_shock = pd.Series(False, index=dataframe.index)
        if self.dp:
            btc_4h = self.dp.get_pair_dataframe(pair="BTC/USDT", timeframe=self.timeframe)
            if btc_4h is not None and not btc_4h.empty:
                b_df = pd.DataFrame({
                    "date": btc_4h["date"],
                    "_b_c": pd.to_numeric(btc_4h["close"], errors="coerce"),
                    "_b_valid": _valid_4h_history(btc_4h),
                }).drop_duplicates(subset="date", keep=False)
                b_df["_b_r1"] = b_df["_b_c"].pct_change(1)
                b_df["_b_r3"] = b_df["_b_c"].pct_change(3)
                b_df["_b_sh"] = b_df["_b_valid"] & ((b_df["_b_r1"] <= -0.04) | (b_df["_b_r3"] <= -0.07))
                aligned = dataframe[["date"]].merge(b_df[["date", "_b_sh"]], on="date", how="left", sort=False)
                btc_shock = aligned["_b_sh"].fillna(False)

        mkt_shock = p_shock.fillna(False) | btc_shock.fillna(False)
        dataframe["shock_any_24h"] = mkt_shock.shift(1, fill_value=False).rolling(6, min_periods=1).max().astype(int)

        # Откат к EMA20 в аптренде
        dataframe["pullback_ema20_sig"] = (
            (dataframe["btc_1d_bull_200"] == 1.0)
            & (c > dataframe["ema50"])
            & (l <= dataframe["ema20"] * 1.003)
            & (c > dataframe["ema20"])
            & (c > o)
            & dataframe["rsi14"].between(40.0, 62.0)
        ).fillna(False).astype(int)

        shock = dataframe["shock_any_24h"] == 1
        s_req = np.where(shock, dataframe["eff_breadth_req"] + 1, dataframe["eff_breadth_req"])
        liq2m = dataframe["turnover_24h_est"].notna() & (dataframe["turnover_24h_est"] >= 2_000_000.0)
        liq5m = dataframe["turnover_24h_est"].notna() & (dataframe["turnover_24h_est"] >= 5_000_000.0)

        # Базовый технический балл Confluence (строго по закрытой свече, с ликвидностью и S4)
        sweep_strong = (
            liq2m
            & (dataframe["sweep_ctx"] == 1)
            & (dataframe["breadth_complete"] == True)
            & dataframe["btc_1d_bull_200"].notna()
            & (dataframe["sweep_breadth"] >= s_req)
        )
        sweep_soft = (
            liq2m
            & (dataframe["sweep_ctx"] == 1)
            & (dataframe["breadth_complete"] == True)
            & dataframe["btc_1d_bull_200"].notna()
            & (dataframe["sweep_breadth"] >= np.where(shock, 3, 2))
        )
        donch_strong = (
            liq5m
            & (~shock)
            & (dataframe["donch_sig"] == 1)
            & (dataframe["btc_1d_bull_200"] == 1.0)
        )
        pullback = liq2m & (~shock) & (dataframe["pullback_ema20_sig"] == 1)
        liq_vol_ok = (dataframe["vol_ratio"] >= 1.25) & liq2m
        overext = dataframe["bb_z"] > 2.6

        tech_score = (
            np.where(sweep_strong, 2, np.where(sweep_soft, 1, 0))
            + np.where(donch_strong, 2, np.where(pullback, 1, 0))
            + np.where(dataframe["bull_candle_pat"] == 1, 1, 0)
            + np.where(liq_vol_ok, 1, 0)
            - np.where(overext, 1, 0)
        )
        dataframe["conf_tech_score"] = tech_score.astype(int)
        dataframe["conf_anchor"] = (sweep_strong | sweep_soft | donch_strong | pullback).astype(int)
        dataframe["conf_trend_led"] = (donch_strong | pullback).astype(int)
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if (
            not self.dp
            or self.dp.runmode != RunMode.DRY_RUN
            or dataframe.empty
            or not hasattr(self.dp, "current_whitelist")
            or not hasattr(self.dp, "get_pair_dataframe")
        ):
            return self._compute_multisleeve_indicators(dataframe, metadata)

        pair = metadata.get("pair", "")
        df_sig = (
            len(dataframe),
            str(dataframe["date"].iloc[0]),
            str(dataframe["date"].iloc[-1]),
            float(dataframe["close"].iloc[-1]),
            float(dataframe["volume"].iloc[-1]),
        )
        wl = tuple(self.dp.current_whitelist() or [])
        btc_1d = self.dp.get_pair_dataframe(pair="BTC/USDT", timeframe="1d")
        btc_sig = (
            (len(btc_1d), str(btc_1d["date"].iloc[-1]), float(btc_1d["close"].iloc[-1]))
            if btc_1d is not None and not btc_1d.empty
            else None
        )
        basket_sig = tuple(
            (p, len(d), str(d["date"].iloc[-1]), float(d["close"].iloc[-1]))
            for p in wl
            for d in (self.dp.get_pair_dataframe(pair=p, timeframe=self.timeframe),)
            if d is not None and not d.empty
        )
        sig = (df_sig, wl, btc_sig, basket_sig)

        cache = getattr(self, "_indicator_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._indicator_cache = cache
        cached = cache.get(pair)
        if cached is not None and cached[0] == sig:
            return cached[1].copy()

        result = self._compute_multisleeve_indicators(dataframe, metadata)
        cache[pair] = (sig, result.copy())
        return result

    @staticmethod
    def _compute_adx14(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        prev_c = close.shift(1)
        tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
        up_move = high.diff()
        down_move = -low.diff()
        plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
        minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)
        alpha = 1.0 / period
        atr = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean().replace(0.0, np.nan)
        plus_di = 100.0 * plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr
        minus_di = 100.0 * minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr
        dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
        return dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    def _sleeve_ledger(self) -> dict[str, dict[str, float]]:
        """Рассчитывает раздельный виртуальный бюджет каждого из 5 рукавов."""
        wallet = float((getattr(self, "config", {}) or {}).get("dry_run_wallet") or 100.0)
        ledger: dict[str, dict[str, float]] = {}
        for key, spec in SLEEVE_BY_KEY.items():
            alloc = round(wallet * spec.weight, 4)
            ledger[key] = {
                "alloc": alloc,
                "realized": 0.0,
                "in_use": 0.0,
                "equity": alloc,
                "free": alloc,
                "open": 0,
                "total": 0,
            }
        try:
            all_trades = Trade.get_trades_proxy()
        except Exception:
            return ledger
        for t in all_trades:
            s_key = sleeve_from_tag(getattr(t, "enter_tag", None))
            if s_key not in ledger:
                continue
            row = ledger[s_key]
            row["total"] += 1
            if getattr(t, "is_open", False):
                row["open"] += 1
                row["in_use"] += float(getattr(t, "stake_amount", 0.0) or 0.0)
            else:
                row["realized"] += float(getattr(t, "close_profit_abs", 0.0) or 0.0)
        for row in ledger.values():
            row["equity"] = max(0.0, row["alloc"] + row["realized"])
            row["free"] = max(0.0, row["equity"] - row["in_use"])
        return ledger

    def _record_sleeve_signal(
        self,
        *,
        sleeve: str,
        pair: str,
        candle_ts: datetime,
        taken: bool,
        reason: str,
        score: int | None = None,
        stake_usdt: float | None = None,
        dedup_key: str | None = None,
    ) -> None:
        if not self.dp or self.dp.runmode != RunMode.DRY_RUN:
            return
        cache = getattr(self, "_recorded_sleeve_signal_keys", None)
        if not isinstance(cache, set):
            cache = set()
            self._recorded_sleeve_signal_keys = cache
        key = (sleeve, pair, str(candle_ts), dedup_key or reason[:80])
        if key in cache:
            return
        if len(cache) >= 2000:
            cache.clear()
        cache.add(key)

        try:
            bind = Trade.session.get_bind()
            if bind is None:
                return
            with bind.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO freqtrade.strategy_sleeve_signals
                            (sleeve, pair, candle_ts, taken, reason, score, stake_usdt)
                        VALUES (:sleeve, :pair, :ts, :taken, :reason, :score, :stake)
                        """
                    ),
                    {
                        "sleeve": sleeve,
                        "pair": pair,
                        "ts": candle_ts,
                        "taken": taken,
                        "reason": reason[:250],
                        "score": score,
                        "stake": stake_usdt,
                    },
                )
        except Exception:
            pass

    @staticmethod
    def _traded_on_current_candle(pair: str, candle_ts: pd.Timestamp) -> bool:
        """Защищает технические рукава от повторного входа в ту же 4h-свечу при 30с поллинге."""
        if pd.isna(candle_ts):
            return False
        candle_close_dt = (candle_ts + pd.Timedelta(hours=4)).to_pydatetime()
        try:
            for t in Trade.get_trades_proxy(pair=pair):
                if is_ai_direct_tag(getattr(t, "enter_tag", None)):
                    continue
                opened = getattr(t, "open_date_utc", None)
                if opened is None:
                    continue
                if opened.tzinfo is None:
                    opened = opened.replace(tzinfo=timezone.utc)
                if opened >= candle_close_dt:
                    return True
        except Exception:
            return False
        return False

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        dataframe["enter_tag"] = ""
        if dataframe.empty:
            return dataframe

        pair = str(metadata.get("pair", ""))

        shock = dataframe["shock_any_24h"] == 1
        s_req = np.where(shock, dataframe["eff_breadth_req"] + 1, dataframe["eff_breadth_req"])
        liq2m = dataframe["turnover_24h_est"].notna() & (dataframe["turnover_24h_est"] >= 2_000_000.0)
        liq5m = dataframe["turnover_24h_est"].notna() & (dataframe["turnover_24h_est"] >= 5_000_000.0)
        liq10m = dataframe["turnover_24h_est"].notna() & (dataframe["turnover_24h_est"] >= 10_000_000.0)

        # s1: лучший базовый режим 5M + мягкий пост-шок S4
        s1_sweep = (
            liq5m
            & (dataframe["sweep_ctx"] == 1)
            & (dataframe["breadth_complete"] == True)
            & dataframe["btc_1d_bull_200"].notna()
            & (dataframe["sweep_breadth"] >= s_req)
            & (dataframe["atr_pct"] > 0)
        )
        s1_donch = (
            (~s1_sweep)
            & liq5m
            & (~shock)
            & (dataframe["donch_sig"] == 1)
            & (dataframe["btc_1d_bull_200"] == 1.0)
            & (dataframe["atr_pct"] > 0)
        )
        s1_tag = np.where(s1_sweep, "s1_sweep_4h", np.where(s1_donch, "s1_donchian_4h", ""))

        # s2: ярусный L7 (sweep >= 2M, donchian >= 5M) + мягкий пост-шок S4
        s2_sweep = (
            liq2m
            & (dataframe["sweep_ctx"] == 1)
            & (dataframe["breadth_complete"] == True)
            & dataframe["btc_1d_bull_200"].notna()
            & (dataframe["sweep_breadth"] >= s_req)
            & (dataframe["atr_pct"] > 0)
        )
        s2_donch = (
            (~s2_sweep)
            & liq5m
            & (~shock)
            & (dataframe["donch_sig"] == 1)
            & (dataframe["btc_1d_bull_200"] == 1.0)
            & (dataframe["atr_pct"] > 0)
        )
        s2_tag = np.where(s2_sweep, "s2_sweep_4h", np.where(s2_donch, "s2_donchian_4h", ""))

        # s3: Confluence + мягкий пост-шок S4 (порог >= 4 технически; в DRY_RUN учитывается AI delta)
        s3_ok = (
            (dataframe["conf_anchor"] == 1)
            & (dataframe["conf_tech_score"] >= 4)
            & (dataframe["atr_pct"] > 0)
        )
        s3_tag = np.where(s3_ok, np.where(dataframe["conf_trend_led"] == 1, "s3_donchian_4h", "s3_conf_4h"), "")

        # s4: консервативный топ ликвидности >= 10M + мягкий пост-шок S4
        s4_sweep = (
            liq10m
            & (dataframe["sweep_ctx"] == 1)
            & (dataframe["breadth_complete"] == True)
            & dataframe["btc_1d_bull_200"].notna()
            & (dataframe["sweep_breadth"] >= s_req)
            & (dataframe["atr_pct"] > 0)
        )
        s4_donch = (
            (~s4_sweep)
            & liq10m
            & (~shock)
            & (dataframe["donch_sig"] == 1)
            & (dataframe["btc_1d_bull_200"] == 1.0)
            & (dataframe["atr_pct"] > 0)
        )
        s4_tag = np.where(s4_sweep, "s4_sweep_4h", np.where(s4_donch, "s4_donchian_4h", ""))

        # Детерминированный выбор для бэктеста и исторических свечей (без заглядывания в будущее)
        tag_cols = [s1_tag, s2_tag, s3_tag, s4_tag]
        chosen_tag = np.full(len(dataframe), "", dtype=object)
        pair_off = int(hashlib.md5(pair.encode("utf-8")).hexdigest()[:6], 16)
        for i in range(len(dataframe)):
            cands = [str(col[i]) for col in tag_cols if str(col[i])]
            if cands:
                pick = (i + pair_off) % len(cands)
                chosen_tag[i] = cands[pick]

        # В живом DRY_RUN на последней закрытой свече подключаем AI confluence, баланс 5 рукавов и AI-рукав s5
        if self.dp and self.dp.runmode == RunMode.DRY_RUN:
            last_idx = len(dataframe) - 1
            chosen_tag[last_idx] = ""
            runtime = self._fetch_runtime_settings()
            ai_mode = runtime.get("ai_signal_mode") if isinstance(runtime, dict) else None
            row = dataframe.iloc[last_idx]
            candle_ts = pd.to_datetime(row["date"], utc=True, errors="coerce")

            cands_live: list[tuple[str, str, int | None]] = []
            for sk, tv, sc in (
                ("s1_liq5m_softshock", str(s1_tag[last_idx]), None),
                ("s2_tiered_2m5m_softshock", str(s2_tag[last_idx]), None),
                ("s4_top10m_softshock", str(s4_tag[last_idx]), None),
            ):
                if tv:
                    cands_live.append((sk, tv, sc))

            # Для s3_confluence_softshock на последней свече разрешаем техн. score >= 3 + ai_score_delta
            tech_sc = int(row["conf_tech_score"])
            if int(row["conf_anchor"]) == 1 and tech_sc >= 3 and float(row["atr_pct"] or 0.0) > 0:
                ai_delta = 0
                if ai_mode in ("confluence", "hybrid"):
                    gate = self._fetch_ai_signal_gate(pair, entry_type="technical")
                    if isinstance(gate, dict) and gate.get("allowed") is True:
                        ai_delta = int(gate.get("ai_score_delta") or 0)
                    else:
                        ai_delta = -99  # fail-closed veto при структурном риске или недоступном воркере
                total_sc = tech_sc + ai_delta
                if total_sc >= 4:
                    tv3 = (
                        "s3_donchian_4h"
                        if int(row["conf_trend_led"]) == 1
                        else ("s3_conf5_4h" if total_sc >= 5 else "s3_conf_4h")
                    )
                    cands_live.append(("s3_confluence_softshock", tv3, total_sc))

            ledger: dict[str, dict[str, float]] | None = None
            if cands_live:
                ledger = self._sleeve_ledger()
                already_traded = self._traded_on_current_candle(pair, candle_ts)
                if already_traded:
                    chosen_tag[last_idx] = ""
                else:
                    eligible = [
                        (sk, tv, sc)
                        for sk, tv, sc in cands_live
                        if (
                            ledger[sk]["open"] < SLEEVE_BY_KEY[sk].max_slots
                            and ledger[sk]["free"] >= self.min_safe_stake_usdt
                        )
                    ]
                    selected = None
                    if eligible:
                        eligible.sort(
                            key=lambda x: (
                                int(ledger[x[0]]["open"]),
                                int(ledger[x[0]]["total"]),
                                hashlib.md5(f"{pair}:{row['date']}:{x[0]}".encode()).hexdigest(),
                            )
                        )
                        selected = eligible[0]
                        chosen_tag[last_idx] = selected[1]
                    else:
                        chosen_tag[last_idx] = ""

                    if not pd.isna(candle_ts):
                        ts_dt = candle_ts.to_pydatetime()
                        for sk, tv, sc in cands_live:
                            is_sel = selected is not None and sk == selected[0]
                            rsn = (
                                f"Выбран рукав ({tv})"
                                if is_sel
                                else ("Занят другим рукавом" if selected is not None else "Недостаточно бюджета/слотов рукава")
                            )
                            self._record_sleeve_signal(
                                sleeve=sk,
                                pair=pair,
                                candle_ts=ts_dt,
                                taken=is_sel,
                                reason=rsn,
                                score=sc,
                                stake_usdt=round(ledger[sk]["free"], 2),
                            )

            # Наблюдательный AI-рукав s5_ai_direct (только если нет технического сигнала и режим = hybrid)
            if str(chosen_tag[last_idx]) == "" and ai_mode == "hybrid" and not pd.isna(candle_ts):
                now_utc = datetime.now(timezone.utc)
                if candle_ts + pd.Timedelta(hours=4) == pd.Timestamp(now_utc).floor("4h"):
                    gate = self._fetch_ai_signal_gate(pair, entry_type="ai")
                    ts_dt = candle_ts.to_pydatetime()
                    if not self._valid_ai_gate(gate, now_utc, expected_mode="hybrid"):
                        reason = (
                            str(gate.get("reason"))
                            if isinstance(gate, dict) and gate.get("allowed") is False
                            else "AI-сигнал, ликвидность или сроки не прошли проверку Freqtrade."
                        )
                        self._record_ai_gate_rejection(pair, gate, now_utc, reason)
                        if (
                            isinstance(gate, dict)
                            and gate.get("analysis_action") == "BUY"
                            and type(gate.get("analysis_id")) is int
                            and gate["analysis_id"] > 0
                        ):
                            ledger = ledger or self._sleeve_ledger()
                            self._record_sleeve_signal(
                                sleeve="s5_ai_direct",
                                pair=pair,
                                candle_ts=ts_dt,
                                taken=False,
                                reason=reason,
                                stake_usdt=round(ledger["s5_ai_direct"]["free"], 2),
                                dedup_key=f"ai_{gate['analysis_id']}:rej:{reason[:40]}",
                            )
                    else:
                        analysis_id = int(gate["analysis_id"])
                        ledger = ledger or self._sleeve_ledger()
                        if self._ai_signal_used(pair, analysis_id):
                            msg = "AI-сигнал уже использован или его состояние неизвестно."
                            self._record_ai_gate_rejection(pair, gate, now_utc, msg)
                            self._record_sleeve_signal(
                                sleeve="s5_ai_direct",
                                pair=pair,
                                candle_ts=ts_dt,
                                taken=False,
                                reason=msg,
                                stake_usdt=round(ledger["s5_ai_direct"]["free"], 2),
                                dedup_key=f"ai_{analysis_id}:used",
                            )
                        else:
                            s5_info = ledger["s5_ai_direct"]
                            s5_spec = SLEEVE_BY_KEY["s5_ai_direct"]
                            if s5_info["open"] < s5_spec.max_slots and s5_info["free"] >= self.min_safe_stake_usdt:
                                chosen_tag[last_idx] = f"ai_{analysis_id}"
                                self._record_sleeve_signal(
                                    sleeve="s5_ai_direct",
                                    pair=pair,
                                    candle_ts=ts_dt,
                                    taken=True,
                                    reason=f"Выбран AI-рукав (ai_{analysis_id})",
                                    stake_usdt=round(s5_info["free"], 2),
                                    dedup_key=f"ai_{analysis_id}:taken",
                                )
                            else:
                                msg = "Недостаточно бюджета/слотов AI-рукава s5_ai_direct."
                                self._record_ai_gate_rejection(pair, gate, now_utc, msg)
                                self._record_sleeve_signal(
                                    sleeve="s5_ai_direct",
                                    pair=pair,
                                    candle_ts=ts_dt,
                                    taken=False,
                                    reason=msg,
                                    stake_usdt=round(s5_info["free"], 2),
                                    dedup_key=f"ai_{analysis_id}:cap",
                                )

        active = chosen_tag != ""
        dataframe.loc[active, "enter_long"] = 1
        dataframe.loc[active, "enter_tag"] = chosen_tag[active]
        return dataframe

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
        s_key = sleeve_from_tag(entry_tag)
        if s_key is None or s_key not in SLEEVE_BY_KEY:
            return 0.0
        spec = SLEEVE_BY_KEY[s_key]
        ledger = self._sleeve_ledger()
        info = ledger[s_key]
        if (
            info["open"] >= spec.max_slots
            or info["free"] < self.min_safe_stake_usdt
            or max_stake < self.min_safe_stake_usdt
        ):
            return 0.0
        # Реинвестируем прибыль внутри собственного капитала рукава в пределах лимитов
        wallet = float((getattr(self, "config", {}) or {}).get("dry_run_wallet") or 100.0)
        order_cap = min(150.0, max(15.0, round(wallet * 0.25, 2)))
        base_pct = 0.28 if entry_tag == "s3_conf5_4h" else spec.base_stake_pct
        base_target = round(info["equity"] * base_pct, 2)
        target = max(self.min_safe_stake_usdt, min(base_target, info["free"], max_stake, order_cap))
        if min_stake is not None and target < min_stake:
            return 0.0
        return float(round(target, 2))

    def _execution_rr_allowed(self, pair: str, rate: float, entry_tag: str | None, now: datetime) -> bool:
        try:
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if df.empty:
                return False
            row = df.iloc[-1]
            candle = pd.to_datetime(row["date"], utc=True)
            request_time = pd.to_datetime(now, utc=True)
            now_utc = pd.Timestamp.now(tz="UTC")
            if request_time > now_utc or now_utc - request_time > pd.Timedelta(seconds=30):
                return False
            if candle + pd.Timedelta(hours=4) != now_utc.floor("4h"):
                return False
            atr = float(row["atr_pct"])
            if not math.isfinite(atr) or atr <= 0:
                return False
            orderbook = self.dp.orderbook(pair, 1)
            now_utc = pd.Timestamp.now(tz="UTC")
            if now_utc - request_time > pd.Timedelta(seconds=30) or candle + pd.Timedelta(hours=4) != now_utc.floor("4h"):
                return False
            observed = pd.to_datetime(orderbook["timestamp"], unit="ms", utc=True)
            if observed > now_utc or now_utc - observed > pd.Timedelta(seconds=10):
                return False
            bid = float(orderbook["bids"][0][0])
            ask = float(orderbook["asks"][0][0])
            if not math.isfinite(bid) or not math.isfinite(ask) or bid <= 0 or ask < bid:
                return False
            spread_pct = (ask - bid) * 200 / (ask + bid)
            if is_trend_entry_tag(entry_tag):
                stop = max(-0.12, min(-0.025, -self.donchian_sl_atr_mult * atr))
                target = min(0.30, max(0.03, self.donchian_tp_atr_mult * atr))
            else:
                stop = max(-0.10, min(-0.02, -self.sweep_sl_atr_mult * atr))
                target = min(0.25, max(0.025, self.sweep_tp_atr_mult * atr))
            result = evaluate_execution_risk_reward(
                entry_price=rate,
                stop_price=rate * (1 + stop),
                target_price=rate * (1 + target),
                fee_rate=self.config.get("fee"),
                spread_pct=spread_pct,
                minimum_ratio=self.min_net_execution_rr,
            )
            return result.allowed
        except Exception:
            return False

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
        s_key = sleeve_from_tag(entry_tag)
        if s_key is None or s_key not in SLEEVE_BY_KEY:
            return False
        spec = SLEEVE_BY_KEY[s_key]
        ledger = self._sleeve_ledger()
        info = ledger[s_key]
        order_quote = float(amount) * float(rate)
        if info["open"] >= spec.max_slots or order_quote < self.min_safe_stake_usdt:
            return False
        if order_quote > info["free"] + 0.05:
            return False

        if self.dp and self.dp.runmode not in (RunMode.DRY_RUN, RunMode.LIVE):
            return True

        ts_utc = (
            current_time.astimezone(timezone.utc)
            if current_time.tzinfo
            else current_time.replace(tzinfo=timezone.utc)
        )
        is_ai_entry = is_ai_direct_tag(entry_tag)

        def record_ai_outcome(allowed_flag: bool, reason_text: str) -> None:
            if is_ai_entry:
                self._record_entry_decision(
                    pair=pair,
                    risk_context_id=None,
                    checked_at=ts_utc,
                    allowed=allowed_flag,
                    reasons=[reason_text],
                    entry_tag=entry_tag,
                )

        runtime = self._fetch_runtime_settings()
        risk_ctx = self._fetch_risk_context()
        if not isinstance(runtime, dict):
            record_ai_outcome(False, "Настройки AI недоступны.")
            return False

        ai_mode = runtime.get("ai_signal_mode")
        if ai_mode not in ("off", "veto", "confluence", "hybrid"):
            record_ai_outcome(False, "Режим AI не поддерживает данный вход.")
            return False
        if is_ai_entry and ai_mode != "hybrid":
            record_ai_outcome(False, "AI-рукав отключён в текущем режиме.")
            return False

        actual_wl = list(self.config.get("exchange", {}).get("pair_whitelist", []))
        if self.dp and hasattr(self.dp, "current_whitelist"):
            try:
                wl = self.dp.current_whitelist()
                if wl:
                    actual_wl = list(wl)
            except Exception:
                pass

        open_trades = Trade.get_open_trades()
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
            logger.warning("Вход %s [%s] заблокирован risk_guard: %s", pair, s_key, "; ".join(reasons))
            return False

        if is_ai_entry:
            gate = self._fetch_ai_signal_gate(pair, entry_type="ai")
            gate_allowed = isinstance(gate, dict) and gate.get("allowed") is True and gate.get("mode") == "hybrid"
            reason = gate.get("reason") if isinstance(gate, dict) else "AI gate недоступен (fail-closed)"
            if gate_allowed:
                if not self._valid_ai_gate(gate, ts_utc, expected_mode="hybrid"):
                    gate_allowed, reason = False, "AI-сигнал, ликвидность или сроки не прошли повторную проверку."
                elif entry_tag != f"ai_{gate['analysis_id']}":
                    gate_allowed, reason = False, "Появился другой AI-разбор; предыдущий сигнал заменён."
                elif self._ai_signal_used(pair, gate["analysis_id"]):
                    gate_allowed, reason = False, "AI-сигнал уже использован или его состояние неизвестно."
            if not gate_allowed:
                logger.warning("Вход %s [%s] заблокирован AI gate [hybrid]: %s", pair, s_key, reason)
                record_ai_outcome(False, str(reason))
                return False

            if not self._execution_rr_allowed(pair, rate, entry_tag, current_time):
                record_ai_outcome(False, "Не подтверждены актуальные данные или R:R исполнения после издержек.")
                return False

            claimed = self._claim_ai_signal(pair, gate["analysis_id"])
            record_ai_outcome(
                claimed,
                "Проверки пройдены; попытка ещё не подтверждает исполнение."
                if claimed
                else "Не удалось зарегистрировать единственную попытку по AI-сигналу.",
            )
            return claimed

        if ai_mode in ("veto", "confluence", "hybrid"):
            gate = self._fetch_ai_signal_gate(pair, entry_type="technical")
            gate_ok = isinstance(gate, dict) and gate.get("allowed") is True and gate.get("mode") == ai_mode
            if not gate_ok:
                reason = gate.get("reason") if isinstance(gate, dict) else "AI gate недоступен (fail-closed)"
                logger.warning("Вход %s [%s] заблокирован AI/новостями: %s", pair, s_key, reason)
                return False
            if (
                s_key == "s3_confluence_softshock"
                and ai_mode in ("confluence", "hybrid")
                and int(gate.get("ai_score_delta") or 0) < 0
            ):
                logger.warning(
                    "Вход %s [%s] отклонён: отрицательный AI delta (%s).",
                    pair,
                    s_key,
                    gate.get("ai_score_delta"),
                )
                return False

        return self._execution_rr_allowed(pair, rate, entry_tag, current_time)
