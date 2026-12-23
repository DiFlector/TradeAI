from __future__ import annotations

import json
import logging
import math
import os
import urllib.request
from datetime import datetime, timezone

import pandas as pd

from DualRegimeBasketStrategy import DualRegimeBasketStrategy
from freqtrade.enums import RunMode
from freqtrade.persistence import Trade
from sqlalchemy import text
from tradeai_shared.entry_risk_evaluator import reconcile_ai_signal_claims
from tradeai_shared.entry_liquidity import evaluate_ai_entry_liquidity
from tradeai_shared.news_event_policy import NEWS_EVENT_MODEL, NEWS_EVENT_VERSION
from tradeai_shared.risk_valuation import evaluate_execution_risk_reward

logger = logging.getLogger(__name__)


class AIAssistedDualRegimeStrategy(DualRegimeBasketStrategy):
    """
    Этап A7 (Вариант 2 — строго Spot и dry-run):
    Наследует базовую DualRegimeBasketStrategy и добавляет fail-closed проверку AI-сигнала
    через GET /api/v1/ai/gate/{symbol} согласно app.runtime_settings.ai_signal_mode:
    - 'off': базовое поведение без AI-фильтра (для A/B-сравнения);
    - 'veto' (Режим 2А): AI вето-фильтр (блокирует вход при HOLD/SELL, high-impact негативе,
      просроченном TTL или недоступности ai-worker);
    - 'signal' (Режим 2Б): требует подтверждённый свежий BUY с risk_check_passed=True и confidence >= 0.60.

    Открытые позиции и их Stop-Loss при сбое AI-контура никогда не отменяются.
    """

    min_net_execution_rr: float = 1.65
    signal_poll_interval_secs: float = 30.0
    news_poll_interval_secs: float = 30.0

    def _reconcile_ai_claims(self, current_time: datetime) -> None:
        """После рестарта и на каждом цикле сверяет claimed AI-сигналы с виртуальными сделками."""
        try:
            all_trades = Trade.get_trades_proxy()
            by_tag = {
                str(t.enter_tag): int(t.id)
                for t in all_trades
                if getattr(t, "enter_tag", None) and str(t.enter_tag).startswith("ai_")
            }
            reconcile_ai_signal_claims(
                Trade.session.get_bind(),
                trades_by_tag=by_tag,
                now_utc=current_time,
            )
        except Exception as exc:
            logger.debug("Сверка ai_signal_consumptions пропущена (%s)", type(exc).__name__)

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        # Во 2Б анализ появляется уже после закрытия свечи и имеет короткий TTL.
        # В остальных режимах сохраняем штатный расчёт по новым свечам.
        if self.dp and self.dp.runmode == RunMode.DRY_RUN:
            self._reconcile_ai_claims(current_time)
            runtime = self._fetch_runtime_settings()
            if runtime and runtime.get("ai_signal_mode") in ("veto", "signal"):
                self._refresh_news_exit_cache(current_time)
            else:
                self._news_exit_cache = None
            signal_ready = False
            if runtime and runtime.get("ai_signal_mode") == "signal":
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
                should_poll = last_poll is None or (current_time - last_poll).total_seconds() >= self.signal_poll_interval_secs
                if should_poll:
                    self.process_only_new_candles = False
                    self._last_signal_poll_at = current_time
                else:
                    self.process_only_new_candles = True
            else:
                self.process_only_new_candles = True
                self._last_signal_poll_at = None

    def _refresh_news_exit_cache(self, current_time: datetime) -> None:
        """Один ограниченный read-only запрос на цикл вместо сетевого вызова на каждую позицию."""
        config = getattr(self, "config", {})
        if (not isinstance(config, dict) or config.get("dry_run") is not True or config.get("trading_mode", "spot") != "spot"
                or current_time.tzinfo is None):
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
            logger.warning("Новостной риск недоступен; штатное сопровождение позиции сохранено (%s)", type(exc).__name__)

    def custom_exit(
        self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
        current_profit: float, **kwargs,
    ) -> str | bool | None:
        """Новая причина выхода только по проверенному событию и только для dry-run."""
        base_exit = super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        if base_exit:
            return base_exit
        config = getattr(self, "config", {})
        if (not self.dp or self.dp.runmode != RunMode.DRY_RUN or not isinstance(config, dict)
                or config.get("dry_run") is not True or config.get("trading_mode", "spot") != "spot"
                or current_time.tzinfo is None):
            return None
        data = getattr(self, "_news_exit_cache", None)
        if not isinstance(data, dict) or data.get("state") != "ready" or not isinstance(data.get("exit_signals"), list):
            return None
        try:
            now = pd.Timestamp(current_time)
            created, expires = pd.Timestamp(data["evaluated_at"]), pd.Timestamp(data["expires_at"])
            opened = pd.Timestamp(trade.open_date_utc)
            if (created.tzinfo is None or expires.tzinfo is None or opened.tzinfo is None
                    or not created <= now < expires or expires - created > pd.Timedelta(seconds=45)):
                return None
            for signal in data["exit_signals"]:
                if (not isinstance(signal, dict) or signal.get("symbol") != pair
                        or signal.get("model") != NEWS_EVENT_MODEL or signal.get("analysis_version") != NEWS_EVENT_VERSION
                        or type(signal.get("news_id")) is not int or signal["news_id"] <= 0
                        or signal.get("event") not in {"hack", "delisting", "insolvency", "restriction"}
                        or not isinstance(signal.get("evidence_quote"), str) or len(signal["evidence_quote"].strip()) < 8):
                    continue
                published = pd.Timestamp(signal["published_at"])
                received = pd.Timestamp(signal["received_at"])
                assessed = pd.Timestamp(signal["assessed_at"])
                if (published.tzinfo is None or received.tzinfo is None or assessed.tzinfo is None
                        or not max(published, received) <= assessed <= created <= now
                        or assessed <= opened or now - published > pd.Timedelta(hours=6)):
                    continue
                return f"news_qwen_{signal['news_id']}"
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        return None

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        if (
            not self.dp
            or self.dp.runmode != RunMode.DRY_RUN
            or dataframe.empty
            or not hasattr(self.dp, "current_whitelist")
            or not hasattr(self.dp, "get_pair_dataframe")
        ):
            return super().populate_indicators(dataframe, metadata)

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

        result = super().populate_indicators(dataframe, metadata)
        cache[pair] = (sig, result.copy())
        return result

    @staticmethod
    def _valid_ai_gate(gate: dict | None, now: datetime) -> bool:
        if not isinstance(gate, dict) or gate.get("mode") != "signal" or gate.get("allowed") is not True or gate.get("signal_triggered") is not True:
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
            return bool(created.tzinfo is not None and expires.tzinfo is not None and created <= now_utc < expires and evaluate_ai_entry_liquidity(volume, spread).allowed)
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

    def _record_ai_gate_rejection(self, pair: str, gate: dict | None, now: datetime, reason: str) -> None:
        """Фиксирует действительно увиденный отказ без записи на каждом цикле бота."""
        if (not isinstance(gate, dict) or gate.get("analysis_action") != "BUY"
                or type(gate.get("analysis_id")) is not int or gate["analysis_id"] <= 0):
            return
        recent = getattr(self, "_ai_gate_rejections", None)
        if not isinstance(recent, dict):
            recent = {}
            self._ai_gate_rejections = recent
        key = (pair, gate["analysis_id"], reason)
        previous = recent.get(key)
        if previous is not None and 0 <= (now-previous).total_seconds() < 900:
            return
        if len(recent) >= 500:
            recent.clear()
        recent[key] = now
        self._record_entry_decision(pair=pair, risk_context_id=None, checked_at=now,
                                    allowed=False, reasons=[reason], entry_tag=f"ai_{gate['analysis_id']}")

    def _ai_signal_used(self, pair: str, analysis_id: int) -> bool:
        try:
            with Trade.session.get_bind().connect() as conn:
                claimed = conn.execute(text("SELECT 1 FROM freqtrade.ai_signal_consumptions WHERE analysis_id=:id"), {"id": analysis_id}).first()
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
                    text("INSERT INTO freqtrade.ai_signal_consumptions (analysis_id, pair) VALUES (:id, :pair) ON CONFLICT DO NOTHING RETURNING analysis_id"),
                    {"id": analysis_id, "pair": pair},
                ).first()
            return row is not None
        except Exception as exc:
            logger.warning("Fail-closed: не удалось зафиксировать AI-сигнал %s (%s)", analysis_id, type(exc).__name__)
            return False

    def _execution_rr_allowed(self, pair: str, rate: float, entry_tag: str | None, now: datetime) -> bool:
        """Проверяет действительные ATR-уровни стратегии и свежий стакан перед входом."""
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
            if entry_tag == "donchian_4h":
                stop = max(-0.12, min(-0.025, -self.donchian_sl_atr_mult * atr))
                target = min(0.30, max(0.03, self.donchian_tp_atr_mult * atr))
            else:
                stop = max(-0.10, min(-0.02, -self.sweep_sl_atr_mult * atr))
                target = min(0.25, max(0.025, self.sweep_tp_atr_mult * atr))
            result = evaluate_execution_risk_reward(
                entry_price=rate, stop_price=rate * (1 + stop), target_price=rate * (1 + target),
                fee_rate=self.config.get("fee"), spread_pct=spread_pct,
                minimum_ratio=self.min_net_execution_rr,
            )
            if not result.allowed:
                logger.warning("Вход %s заблокирован: %s", pair, result.reason)
            return result.allowed
        except Exception as exc:
            logger.warning("Fail-closed: R:R %s недоступен (%s)", pair, type(exc).__name__)
            return False

    def populate_entry_trend(self, dataframe, metadata):
        dataframe = super().populate_entry_trend(dataframe, metadata)
        if not self.dp or self.dp.runmode != RunMode.DRY_RUN or dataframe.empty:
            return dataframe
        runtime = self._fetch_runtime_settings()
        if not isinstance(runtime, dict) or runtime.get("ai_signal_mode") != "signal":
            return dataframe
        # В режиме 2Б используется только текущая строка последней закрытой свечи.
        dataframe["enter_long"] = 0
        dataframe["enter_tag"] = ""
        now = datetime.now(timezone.utc)
        candle_start = pd.to_datetime(dataframe["date"].iloc[-1], utc=True, errors="coerce")
        if pd.isna(candle_start) or candle_start + pd.Timedelta(hours=4) != pd.Timestamp(now).floor("4h"):
            return dataframe
        gate = self._fetch_ai_signal_gate(metadata.get("pair", ""), entry_type="ai")
        if not self._valid_ai_gate(gate, now):
            reason = (str(gate.get("reason")) if isinstance(gate, dict) and gate.get("allowed") is False
                      else "AI-сигнал, ликвидность или сроки не прошли проверку Freqtrade.")
            self._record_ai_gate_rejection(metadata.get("pair", ""), gate, now, reason)
            return dataframe
        analysis_id = gate["analysis_id"]
        if self._ai_signal_used(metadata["pair"], analysis_id):
            self._record_ai_gate_rejection(metadata["pair"], gate, now,
                                           "AI-сигнал уже использован или его состояние неизвестно.")
            return dataframe
        dataframe.loc[dataframe.index[-1], ["enter_long", "enter_tag"]] = (1, f"ai_{analysis_id}")
        return dataframe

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
        if not super().confirm_trade_entry(
            pair=pair,
            order_type=order_type,
            amount=amount,
            rate=rate,
            time_in_force=time_in_force,
            current_time=current_time,
            entry_tag=entry_tag,
            side=side,
            **kwargs,
        ):
            return False

        if self.dp and self.dp.runmode not in (RunMode.DRY_RUN, RunMode.LIVE):
            return True

        runtime = self._fetch_runtime_settings()
        is_ai_entry = bool(entry_tag and entry_tag.startswith("ai_"))
        if runtime is None:
            if is_ai_entry:
                self._record_entry_decision(pair=pair, risk_context_id=None, checked_at=current_time,
                                            allowed=False, reasons=["Настройки AI недоступны."], entry_tag=entry_tag)
            return False

        ai_mode = runtime.get("ai_signal_mode")

        def record_ai_outcome(allowed: bool, reason: str) -> None:
            if is_ai_entry:
                self._record_entry_decision(pair=pair, risk_context_id=None, checked_at=current_time,
                                            allowed=allowed, reasons=[reason], entry_tag=entry_tag)

        if ai_mode not in ("off", "veto", "signal"):
            record_ai_outcome(False, "Режим AI неизвестен.")
            return False
        if (ai_mode == "signal") != is_ai_entry:
            record_ai_outcome(False, "Тип сигнала не соответствует текущему режиму AI.")
            return False
        if ai_mode in ("veto", "signal"):
            gate = self._fetch_ai_signal_gate(pair, entry_type="ai" if is_ai_entry else "technical")
            allowed = isinstance(gate, dict) and gate.get("allowed") is True and gate.get("mode") == ai_mode
            reason = gate.get("reason") if isinstance(gate, dict) else "AI gate недоступен (fail-closed)"
            if allowed and is_ai_entry:
                if not self._valid_ai_gate(gate, current_time):
                    allowed, reason = False, "AI-сигнал, ликвидность или сроки не прошли повторную проверку."
                elif entry_tag != f"ai_{gate['analysis_id']}":
                    allowed, reason = False, "Появился другой AI-разбор; предыдущий сигнал заменён."
                elif self._ai_signal_used(pair, gate["analysis_id"]):
                    allowed, reason = False, "AI-сигнал уже использован или его состояние неизвестно."
            if not allowed:
                logger.warning("Вход по %s заблокирован AI gate [%s]: %s", pair, ai_mode, reason)
                record_ai_outcome(False, str(reason))
                return False

        if not self._execution_rr_allowed(pair, rate, entry_tag, current_time):
            record_ai_outcome(False, "Не подтверждены актуальные данные или R:R исполнения после издержек.")
            return False
        if is_ai_entry:
            claimed = self._claim_ai_signal(pair, gate["analysis_id"])
            record_ai_outcome(claimed, "Проверки пройдены; попытка ещё не подтверждает исполнение." if claimed
                              else "Не удалось зарегистрировать единственную попытку по AI-сигналу.")
            return claimed
        return True
