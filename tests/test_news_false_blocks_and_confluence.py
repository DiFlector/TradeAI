"""Юнит-тесты для удаления ложных новостных блокировок, режима confluence, лимитов 100 USDT и MultiSleeveDryRunStrategy."""
from __future__ import annotations

import json
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path("/work") if Path("/work/services").is_dir() else Path(__file__).resolve().parents[1]
for rel in ("services/shared", "services/backend", "services/ai-worker", "services/freqtrade/user_data/strategies"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from tradeai_ai_worker.news_advisory import (
    ADVISORY_VERSION,
    AssetHypothesis,
    _ground_asset,
    analyze_news_locally,
    build_news_prompt,
)
from tradeai_ai_worker.news_engine import (
    _http_get_bytes,
    classify_sentiment_and_impact,
    parse_telegram_channel_html,
)
from tradeai_ai_worker.news_trade_events import analyze_news_event_locally
from tradeai_backend.news_trade_risk import load_news_trade_risk
from tradeai_shared.ai_signal_gate import AISignalGateInput, evaluate_ai_signal_gate
from tradeai_shared.entry_risk_evaluator import evaluate_precomputed_entry_risk
from tradeai_shared.news_event_policy import (
    NEWS_EVENT_VERSION,
    NewsEvent,
    evaluate_news_event,
    resolve_news_event_decisions,
    supports_virtual_exit,
)
from tradeai_shared.news_symbols import extract_related_symbols
from tradeai_shared.risk_context_contract import risk_config_fingerprint, risk_state_fingerprint


class NewsFalseBlocksTests(unittest.TestCase):
    def test_false_positive_news_events_do_not_block(self) -> None:
        # #18704 Ethereum quantum security (нет реального взлома)
        ev1 = NewsEvent(
            symbol="ETH/USDT",
            event="hack",
            claim="reported",
            relation="none",
            importance="high",
            evidence_quote="Ethereum developers have agreed to remove a major anti-censorship feature from the planned Hegotá upgrade",
            reason="Квантовая безопасность",
        )
        d1 = evaluate_news_event(
            ev1,
            title="Ethereum puts quantum security first, shelves centerpiece of its 2027 upgrade",
            summary="Ethereum developers have agreed to remove a major anti-censorship feature from the planned Hegotá upgrade as concerns over AI-assisted cryptography attacks accelerate work on quantum-resistant signatures.",
            allowed_symbols={"ETH/USDT"},
        )
        self.assertEqual(d1.action, "none")

        # #26885 Спор кастодиана без взлома
        ev2 = NewsEvent(
            symbol="BTC/USDT",
            event="hack",
            claim="reported",
            relation="none",
            importance="high",
            evidence_quote="Trump Media twice announced that Anchorage would safeguard its bitcoin.",
            reason="Отрицание кастодианства",
        )
        d2 = evaluate_news_event(
            ev2,
            title="Custody firm Anchorage says it was never Trump Media's bitcoin custodian",
            summary="Trump Media twice announced that Anchorage would safeguard its bitcoin.",
            allowed_symbols={"BTC/USDT"},
        )
        self.assertEqual(d2.action, "none")

        # #24703 Маржинальные ликвидации по займу != корпоративное банкротство
        ev3 = NewsEvent(
            symbol="BTC/USDT",
            event="market_move",
            claim="reported",
            relation="direct",
            importance="high",
            evidence_quote="The Bitcoin index specified in Trump Media’s loan agreement fell below an independently estimated liquidation range.",
            reason="Ликвидация залога по займу",
        )
        d3 = evaluate_news_event(
            ev3,
            title="Trump Media Could Get Rekt as Bitcoin Breaches Estimated Loan Liquidation Levels",
            summary="The Bitcoin index specified in Trump Media’s loan agreement fell below an independently estimated liquidation range.",
            allowed_symbols={"BTC/USDT"},
        )
        self.assertEqual(d3.action, "none")

    def test_real_structural_risks_still_block_and_exit(self) -> None:
        hack = NewsEvent(
            symbol="ETH/USDT",
            event="hack",
            claim="reported",
            relation="direct",
            importance="high",
            evidence_quote="Exchange confirms ETH worth $400 million was stolen in a hack.",
            reason="Подтверждённый взлом",
        )
        dec = evaluate_news_event(hack, title=hack.evidence_quote, summary="", allowed_symbols={"ETH/USDT"})
        self.assertEqual(dec.action, "negative_reported")
        self.assertTrue(supports_virtual_exit(dec, title=hack.evidence_quote, summary=""))

        bankrupt = NewsEvent(
            symbol="SOL/USDT",
            event="insolvency",
            claim="reported",
            relation="direct",
            importance="high",
            evidence_quote="Issuer of SOL product files for bankruptcy protection.",
            reason="Банкротство",
        )
        dec_b = evaluate_news_event(bankrupt, title=bankrupt.evidence_quote, summary="", allowed_symbols={"SOL/USDT"})
        self.assertEqual(dec_b.action, "negative_reported")
        self.assertTrue(supports_virtual_exit(dec_b, title=bankrupt.evidence_quote, summary=""))

    def test_single_uncertain_preserves_original_reason(self) -> None:
        single = evaluate_news_event(
            NewsEvent(
                symbol="NEAR/USDT",
                event="etf_approval",
                claim="reported",
                relation="direct",
                importance="high",
                evidence_quote="Fidelity has filed for two new exchange-traded funds with the SEC — one tracking NEAR",
                reason="Заявка ETF",
            ),
            title="Wall Street giant Fidelity files for NEAR ETF",
            summary="Fidelity has filed for two new exchange-traded funds with the SEC — one tracking NEAR",
            allowed_symbols={"NEAR/USDT"},
        )
        resolved = resolve_news_event_decisions([single])
        self.assertEqual(resolved[0].action, "uncertain")
        self.assertNotIn("Противоречивые", resolved[0].reason)

    def test_keywords_v2_false_alarm_filter(self) -> None:
        self.assertNotEqual(
            classify_sentiment_and_impact("JPMorgan says bitcoin short covering has begun after ‘extreme’ bearish positioning"),
            ("negative", "high"),
        )
        self.assertNotEqual(
            classify_sentiment_and_impact("Binance serves North Korean hackers a court order via 23,444 tiny bitcoin payments"),
            ("negative", "high"),
        )
        self.assertEqual(
            classify_sentiment_and_impact("Exchange announces urgent delisting and hacked ETH drain"),
            ("negative", "high"),
        )


class ConfluenceGateAnd100UsdtRiskTests(unittest.TestCase):
    def test_confluence_gate_deltas_and_fail_closed(self) -> None:
        now = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)
        # Fail-closed без worker / при критичном негативе
        unhealthy = evaluate_ai_signal_gate(
            AISignalGateInput(symbol="BTC/USDT", mode="confluence", entry_type="technical", now_utc=now, ai_worker_healthy=False)
        )
        self.assertFalse(unhealthy.allowed)
        self.assertTrue(unhealthy.vetoed)

        neg = evaluate_ai_signal_gate(
            AISignalGateInput(symbol="BTC/USDT", mode="confluence", entry_type="technical", now_utc=now, has_high_negative_news=True)
        )
        self.assertFalse(neg.allowed)

        # AI-only entry запрещён в confluence (нужен тех. якорь)
        ai_only = evaluate_ai_signal_gate(
            AISignalGateInput(symbol="BTC/USDT", mode="confluence", entry_type="ai", now_utc=now)
        )
        self.assertFalse(ai_only.allowed)

        # BUY +1, HOLD 0, SELL -1
        d_buy = evaluate_ai_signal_gate(
            AISignalGateInput(
                symbol="BTC/USDT", mode="confluence", entry_type="technical", now_utc=now,
                analysis_id=10, analysis_action="BUY", analysis_confidence=0.72, analysis_risk_check_passed=True,
            )
        )
        self.assertTrue(d_buy.allowed)
        self.assertEqual(d_buy.ai_score_delta, 1)

        d_hold = evaluate_ai_signal_gate(
            AISignalGateInput(
                symbol="BTC/USDT", mode="confluence", entry_type="technical", now_utc=now,
                analysis_id=11, analysis_action="HOLD", analysis_confidence=0.65, analysis_risk_check_passed=True,
            )
        )
        self.assertTrue(d_hold.allowed)
        self.assertEqual(d_hold.ai_score_delta, 0)

        d_sell = evaluate_ai_signal_gate(
            AISignalGateInput(
                symbol="BTC/USDT", mode="confluence", entry_type="technical", now_utc=now,
                analysis_id=12, analysis_action="SELL", analysis_confidence=0.70, analysis_risk_check_passed=True,
            )
        )
        self.assertTrue(d_sell.allowed)
        self.assertEqual(d_sell.ai_score_delta, -1)

    def test_hybrid_gate_technical_and_ai_modes(self) -> None:
        now = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
        # technical в hybrid возвращает ai_score_delta как confluence
        t_buy = evaluate_ai_signal_gate(
            AISignalGateInput(
                symbol="BTC/USDT", mode="hybrid", entry_type="technical", now_utc=now,
                analysis_id=1, analysis_action="BUY", analysis_confidence=0.72, analysis_risk_check_passed=True,
            )
        )
        self.assertTrue(t_buy.allowed and t_buy.mode == "hybrid" and t_buy.ai_score_delta == 1)
        t_hold = evaluate_ai_signal_gate(
            AISignalGateInput(
                symbol="BTC/USDT", mode="hybrid", entry_type="technical", now_utc=now,
                analysis_id=2, analysis_action="HOLD", analysis_confidence=0.65, analysis_risk_check_passed=True,
            )
        )
        self.assertTrue(t_hold.allowed and t_hold.ai_score_delta == 0)
        t_sell = evaluate_ai_signal_gate(
            AISignalGateInput(
                symbol="BTC/USDT", mode="hybrid", entry_type="technical", now_utc=now,
                analysis_id=3, analysis_action="SELL", analysis_confidence=0.70, analysis_risk_check_passed=True,
            )
        )
        self.assertTrue(t_sell.allowed and t_sell.ai_score_delta == -1)

        # ai в hybrid строго fail-closed
        self.assertFalse(
            evaluate_ai_signal_gate(
                AISignalGateInput(symbol="BTC/USDT", mode="hybrid", entry_type="ai", now_utc=now, ai_worker_healthy=False)
            ).allowed
        )
        self.assertFalse(
            evaluate_ai_signal_gate(
                AISignalGateInput(symbol="BTC/USDT", mode="hybrid", entry_type="ai", now_utc=now, has_high_negative_news=True)
            ).allowed
        )
        self.assertFalse(
            evaluate_ai_signal_gate(
                AISignalGateInput(
                    symbol="BTC/USDT", mode="hybrid", entry_type="ai", now_utc=now,
                    analysis_id=4, analysis_action="BUY", analysis_confidence=0.70, analysis_risk_check_passed=True,
                    analysis_expires_at=now - timedelta(seconds=1),
                )
            ).allowed
        )
        self.assertFalse(
            evaluate_ai_signal_gate(
                AISignalGateInput(
                    symbol="BTC/USDT", mode="hybrid", entry_type="ai", now_utc=now,
                    analysis_id=5, analysis_action="HOLD", analysis_confidence=0.70, analysis_risk_check_passed=True,
                    analysis_expires_at=now + timedelta(minutes=10),
                )
            ).allowed
        )
        self.assertFalse(
            evaluate_ai_signal_gate(
                AISignalGateInput(
                    symbol="BTC/USDT", mode="hybrid", entry_type="ai", now_utc=now,
                    analysis_id=6, analysis_action="BUY", analysis_confidence=0.70, analysis_risk_check_passed=False,
                    analysis_expires_at=now + timedelta(minutes=10),
                )
            ).allowed
        )
        self.assertFalse(
            evaluate_ai_signal_gate(
                AISignalGateInput(
                    symbol="BTC/USDT", mode="hybrid", entry_type="ai", now_utc=now,
                    analysis_id=7, analysis_action="BUY", analysis_confidence=0.55, analysis_risk_check_passed=True,
                    analysis_expires_at=now + timedelta(minutes=10),
                )
            ).allowed
        )
        ok_ai = evaluate_ai_signal_gate(
            AISignalGateInput(
                symbol="BTC/USDT", mode="hybrid", entry_type="ai", now_utc=now,
                analysis_id=8, analysis_action="BUY", analysis_confidence=0.72, analysis_risk_check_passed=True,
                analysis_expires_at=now + timedelta(minutes=10),
            )
        )
        self.assertTrue(ok_ai.allowed and ok_ai.signal_triggered and ok_ai.mode == "hybrid")

    def test_100usdt_scaled_limits_and_bybit_min_notional_enforcement(self) -> None:
        now = datetime(2026, 12, 6, 8, 10, tzinfo=timezone.utc)
        candle_ts = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)
        wl = ["BTC/USDT"]
        cfg = {
            "dry_run": True,
            "trading_mode": "spot",
            "stake_currency": "USDT",
            "timeframe": "4h",
            "exchange": {"name": "bybit", "pair_whitelist": wl},
            "dry_run_wallet": 100.0,
            "stake_amount": 8.0,
            "fee": 0.001,
            "max_open_trades": 12,
            "tradable_balance_ratio": 0.99,
        }
        wallets = {"USDT": {"free": 100.0, "used": 0.0, "balance": 100.0}}
        trades: list[dict] = []
        ctx = {
            "id": 1,
            "observed_at": (now - timedelta(seconds=10)).isoformat(),
            "expires_at": (now + timedelta(seconds=40)).isoformat(),
            "environment": "dry_run",
            "data_ready": True,
            "state_fingerprint": risk_state_fingerprint(wallets, trades),
            "config_fingerprint": risk_config_fingerprint(cfg, wl),
            "exposure_quote": 0.0,
            "daily_loss_pct": 0.0,
            "drawdown_pct": 0.0,
            "instruments": {
                "BTC/USDT": {
                    "pair": "BTC/USDT",
                    "price_step": "0.1",
                    "amount_step": "0.000001",
                    "min_amount": "0.000001",
                    "min_notional": "5",
                    "observed_at": (now - timedelta(seconds=10)).isoformat(),
                }
            },
            "spreads": {
                "BTC/USDT": {"spread_pct": 0.01, "observed_at": (now - timedelta(seconds=5)).isoformat()}
            },
        }
        runtime = {"kill_switch_active": False, "dry_run_entries_enabled": True, "max_open_trades": 12, "max_daily_loss_pct": 3.0, "max_drawdown_pct": 10.0}

        # 8 USDT order passes
        ok_8, reasons_8, _ = evaluate_precomputed_entry_risk(
            pair="BTC/USDT", amount=0.00016, rate=50000.0, now_utc=now,
            runtime_settings=runtime, risk_context=ctx, local_wallets=wallets,
            local_trades=trades, local_config=cfg, actual_whitelist=wl, last_closed_candle_ts=candle_ts,
        )
        self.assertTrue(ok_8, msg=f"8 USDT should pass: {reasons_8}")

        # 1 USDT order strictly rejected by Bybit minOrderAmt=5 USDT
        ok_1, reasons_1, _ = evaluate_precomputed_entry_risk(
            pair="BTC/USDT", amount=0.00002, rate=50000.0, now_utc=now,
            runtime_settings=runtime, risk_context=ctx, local_wallets=wallets,
            local_trades=trades, local_config=cfg, actual_whitelist=wl, last_closed_candle_ts=candle_ts,
        )
        self.assertFalse(ok_1)
        self.assertTrue(any("ниже минимума" in r for r in reasons_1))

        # 30 USDT order rejected by scaled 25 USDT max_order_quote
        ok_30, reasons_30, _ = evaluate_precomputed_entry_risk(
            pair="BTC/USDT", amount=0.0006, rate=50000.0, now_utc=now,
            runtime_settings=runtime, risk_context=ctx, local_wallets=wallets,
            local_trades=trades, local_config=cfg, actual_whitelist=wl, last_closed_candle_ts=candle_ts,
        )
        self.assertFalse(ok_30)
        self.assertTrue(any("вне допустимого лимита" in r for r in reasons_30))


class NewsUpgradeTests(unittest.TestCase):
    def test_telegram_parser_and_cyrillic_symbol_extraction(self) -> None:
        html_doc = '''
        <div class="tgme_widget_message_wrap"><div data-post="TreeNewsFeed/9001">
          <div class="tgme_widget_message_text js-message_text">Bitcoin jumps as SEC approves spot BTC ETF<br/>Inflows surge across US desks — link | AI comment</div>
          <a class="tgme_widget_message_date"><time datetime="2026-12-06T07:00:00+00:00"></time></a>
        </div></div>
        <div class="tgme_widget_message_wrap"><div data-post="TreeNewsFeed/9002">
          <div class="tgme_widget_message_text js-message_text">https://forklog.com/rates/</div>
          <a class="tgme_widget_message_date"><time datetime="2026-12-06T07:05:00+00:00"></time></a>
        </div></div>
        '''
        items = parse_telegram_channel_html(html_doc, source="tg_tree_of_alpha", handle="TreeNewsFeed", reliability=0.90)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].url, "https://t.me/TreeNewsFeed/9001")
        self.assertTrue(items[0].publication_time_verified)
        self.assertIn("BTC/USDT", items[0].related_symbols)
        self.assertNotIn("AI comment", items[0].summary)

        # Кириллица и защита от ложных совпадений
        self.assertEqual(extract_related_symbols("Курс биткоина вырос на фоне притока в эфириум и солану"), ["BTC/USDT", "ETH/USDT", "SOL/USDT"])
        self.assertEqual(extract_related_symbols("Обсуждение в прямом эфире: обновление блокчейна кардано"), ["ADA/USDT"])
        self.assertEqual(extract_related_symbols("Хардфорк биткоин кэша отложен"), ["BCH/USDT"])

    def test_versions_prompt_and_typographic_grounding(self) -> None:
        self.assertEqual(NEWS_EVENT_VERSION, "qwen_event_v5")
        self.assertEqual(ADVISORY_VERSION, "grounded_v6_directional")
        prompt = build_news_prompt("Bitcoin jumps", "Institutional inflows push BTC higher", ["BTC/USDT"])
        self.assertIn("недоверенный", prompt[0]["content"].lower())
        self.assertIn("positive", prompt[0]["content"])

        asset = AssetHypothesis(
            symbol="BTC/USDT",
            direction="positive",
            relation="direct",
            strength=6,
            horizon="days",
            explanation="Институциональный приток поддерживает спрос",
            evidence_quote='Fidelity’s ETF “inflows” accelerate for Bitcoin',
            mechanism="Рост чистого притока средств в спотовые ETF увеличивает спрос на BTC.",
        )
        res, grounded = _ground_asset(asset, "Fidelity's ETF \"inflows\" accelerate for Bitcoin", "Institutional demand stays firm.")
        self.assertTrue(grounded)
        self.assertEqual(res.direction, "positive")
        self.assertEqual(res.strength, 6)

    def test_proxy_routing_and_claim_sql_parentheses(self) -> None:
        class _DummyResp:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                return None

        called_proxies: list[dict[str, str]] = []

        def _fake_build_opener(handler):
            called_proxies.append(dict(handler.proxies))

            class _Opener:
                def open(self, req, timeout=8.0):
                    return _DummyResp(b"proxied")

            return _Opener()

        with (
            patch.dict("os.environ", {"TELEGRAM_HTTPS_PROXY": "http://gemini-proxy:7890"}, clear=False),
            patch("tradeai_ai_worker.news_engine.urllib.request.ProxyHandler", side_effect=lambda p: SimpleNamespace(proxies=p)),
            patch("tradeai_ai_worker.news_engine.urllib.request.build_opener", side_effect=_fake_build_opener),
        ):
            out = _http_get_bytes("https://t.me/s/unfolded", timeout=5.0, use_proxy=True)
            self.assertEqual(out, b"proxied")
            self.assertEqual(called_proxies, [{"https": "http://gemini-proxy:7890", "http": "http://gemini-proxy:7890"}])

        with (
            patch.dict("os.environ", {"TELEGRAM_HTTPS_PROXY": "", "GEMINI_HTTPS_PROXY": ""}, clear=False),
            patch("tradeai_ai_worker.news_engine.urllib.request.urlopen", return_value=_DummyResp(b"direct")) as mock_open,
        ):
            out_direct = _http_get_bytes("https://t.me/s/unfolded", timeout=5.0, use_proxy=True)
            self.assertEqual(out_direct, b"direct")
            self.assertTrue(mock_open.called)

        # Проверка сбалансированности SQL-скобок в news_advisory._claim_news
        advisory_src = (ROOT / "services/ai-worker/tradeai_ai_worker/news_advisory.py").read_text(encoding="utf-8")
        sql_block = advisory_src.split("SELECT a.news_id, a.status, a.analysis_version", 1)[1].split("ORDER BY", 1)[0]
        self.assertEqual(sql_block.count("("), sql_block.count(")"))

    def test_qwen_gpu_context_and_keep_alive(self) -> None:
        sent_bodies: list[dict] = []

        class _FakeResp:
            def __init__(self, body_bytes: bytes) -> None:
                self._b = body_bytes

            def read(self, _n: int = -1) -> bytes:
                return self._b

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                return None

        def _fake_open(req, timeout=60.0):
            body = json.loads(req.data.decode("utf-8"))
            sent_bodies.append(body)
            if "facts" in json.dumps(body.get("format", {})):
                reply = {
                    "sentiment": "neutral", "impact": "low", "significance": 2, "category": "other",
                    "facts": ["Биткоин торгуется в диапазоне"], "assumptions": [], "risks": [],
                    "assets": [], "explanation": "Нейтральное сообщение по рынку",
                }
            else:
                reply = {"events": []}
            return _FakeResp(json.dumps({"done_reason": "stop", "message": {"content": json.dumps(reply)}}).encode("utf-8"))

        with (
            patch("tradeai_ai_worker.news_advisory.urllib.request.build_opener", return_value=SimpleNamespace(open=_fake_open)),
            patch("tradeai_ai_worker.news_trade_events.urllib.request.build_opener", return_value=SimpleNamespace(open=_fake_open)),
        ):
            analyze_news_locally("Bitcoin holds range", "Summary text", ["BTC/USDT"], model="qwen3:4b-instruct-2507-q4_K_M")
            analyze_news_event_locally("Bitcoin holds range", "Summary text", ["BTC/USDT"])

        self.assertEqual(len(sent_bodies), 2)
        for body in sent_bodies:
            self.assertEqual(body["keep_alive"], "10m")
            self.assertEqual(body["options"]["num_ctx"], 2048)

    def test_news_trade_risk_limit_and_fast_empty_events(self) -> None:
        now = datetime(2026, 12, 6, 14, 0, tzinfo=timezone.utc)
        rows = [
            {
                "id": i, "source": "coindesk", "title": f"Headline {i}", "summary": "Text",
                "url": f"https://example.com/{i}", "published_at": now - timedelta(minutes=10),
                "created_at": now - timedelta(minutes=9), "publication_time_verified": True,
                "publication_verified_at": now - timedelta(minutes=9), "symbols": ["BTC/USDT"],
                "status": "ready", "payload": {"model_output": {"events": []}},
                "assessed_at": now - timedelta(minutes=5), "model": "qwen3:4b-instruct-2507-q4_K_M",
                "analysis_version": "qwen_event_v5",
            }
            for i in range(450)
        ]

        class _FakeResult:
            def __init__(self, scalar=None, first_map=None, all_maps=None):
                self._scalar = scalar
                self._first = first_map
                self._all = all_maps or []

            def scalar_one(self):
                return self._scalar

            def mappings(self):
                return SimpleNamespace(first=lambda: self._first, all=lambda: self._all)

        class _FakeConn:
            def __init__(self, row_pool):
                self._rows = row_pool

            def execute(self, stmt, params=None):
                sql = str(stmt)
                if "news_event_model_health" in sql:
                    return _FakeResult(first_map={"reachable": True, "checked_at": now - timedelta(seconds=15), "consecutive_errors": 0})
                if "news_source_health" in sql:
                    return _FakeResult(scalar=10)
                limit = int((params or {}).get("limit_rows", 2001))
                return _FakeResult(all_maps=self._rows[:limit])

        with patch.dict("os.environ", {"AI_NEWS_INTERVAL_SECS": "300"}, clear=False):
            # 450 новостей > прежнего потолка 400 -> при новом DEFAULT=2000 всё проходит как ready
            ok_res = load_news_trade_risk(_FakeConn(rows), now_utc=now)
            self.assertEqual(ok_res["state"], "ready")
            self.assertEqual(ok_res["blocked"], {})

        with patch.dict("os.environ", {"AI_NEWS_INTERVAL_SECS": "300", "NEWS_TRADE_RISK_MAX_ROWS": "449"}, clear=False):
            # Превышение заданного лимита fail-closed переводит гейт в unavailable
            over_res = load_news_trade_risk(_FakeConn(rows), now_utc=now)
            self.assertEqual(over_res["state"], "unavailable")
            self.assertIn("Слишком много", over_res["reason"])


class MultiSleeveStrategyTests(unittest.TestCase):
    def test_sleeve_budget_isolation_and_reinvestment(self) -> None:
        try:
            from MultiSleeveDryRunStrategy import MultiSleeveDryRunStrategy
        except Exception as exc:
            self.skipTest(f"freqtrade not available in host python: {exc}")

        strat = object.__new__(MultiSleeveDryRunStrategy)
        strat.config = {"dry_run_wallet": 200.0}
        now = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)

        # 5 рукавов × 40 USDT при dry_run_wallet=200:
        # s1 заполнила все 4 слота (4 × 8 USDT = 32 USDT -> open==4, block)
        # s2 свободна (alloc=40 USDT -> 40*0.20 = 8.0)
        # s3 заработала +20 USDT (equity=60 USDT -> 60*0.20 = 12.0)
        # s4 усадка -20 USDT (equity=20 USDT -> 20*0.20=4.0, clamp до 6.0 безопасного мин. Bybit)
        # s5_ai_direct свободна (alloc=40 USDT -> 40*0.25 = 10.0)
        mock_trades = [
            SimpleNamespace(enter_tag="s1_sweep_4h", is_open=True, stake_amount=8.0, close_profit_abs=0.0),
            SimpleNamespace(enter_tag="s1_sweep_4h", is_open=True, stake_amount=8.0, close_profit_abs=0.0),
            SimpleNamespace(enter_tag="s1_donchian_4h", is_open=True, stake_amount=8.0, close_profit_abs=0.0),
            SimpleNamespace(enter_tag="s1_donchian_4h", is_open=True, stake_amount=8.0, close_profit_abs=0.0),
            SimpleNamespace(enter_tag="s3_conf_4h", is_open=False, stake_amount=8.0, close_profit_abs=20.0),
            SimpleNamespace(enter_tag="s4_sweep_4h", is_open=False, stake_amount=8.0, close_profit_abs=-20.0),
        ]
        with patch("MultiSleeveDryRunStrategy.Trade.get_trades_proxy", return_value=mock_trades):
            s1_stake = strat.custom_stake_amount(
                pair="ETH/USDT", current_time=now, current_rate=2000.0,
                proposed_stake=6.0, min_stake=5.0, max_stake=50.0, leverage=1.0,
                entry_tag="s1_sweep_4h", side="long",
            )
            self.assertEqual(s1_stake, 0.0)

            s2_stake = strat.custom_stake_amount(
                pair="ETH/USDT", current_time=now, current_rate=2000.0,
                proposed_stake=6.0, min_stake=5.0, max_stake=50.0, leverage=1.0,
                entry_tag="s2_sweep_4h", side="long",
            )
            self.assertEqual(s2_stake, 8.0)

            s3_stake = strat.custom_stake_amount(
                pair="ETH/USDT", current_time=now, current_rate=2000.0,
                proposed_stake=6.0, min_stake=5.0, max_stake=50.0, leverage=1.0,
                entry_tag="s3_conf_4h", side="long",
            )
            self.assertEqual(s3_stake, 12.0)

            s4_stake = strat.custom_stake_amount(
                pair="ETH/USDT", current_time=now, current_rate=2000.0,
                proposed_stake=6.0, min_stake=5.0, max_stake=50.0, leverage=1.0,
                entry_tag="s4_sweep_4h", side="long",
            )
            self.assertEqual(s4_stake, 6.0)

            s5_stake = strat.custom_stake_amount(
                pair="BTC/USDT", current_time=now, current_rate=50000.0,
                proposed_stake=6.0, min_stake=5.0, max_stake=50.0, leverage=1.0,
                entry_tag="ai_158", side="long",
            )
            self.assertEqual(s5_stake, 10.0)

    def test_hybrid_ai_sleeve_s5_polling_dedup_and_confirm(self) -> None:
        try:
            from MultiSleeveDryRunStrategy import MultiSleeveDryRunStrategy
            from freqtrade.enums import RunMode
        except Exception as exc:
            self.skipTest(f"freqtrade not available in host python: {exc}")

        import io

        strat = object.__new__(MultiSleeveDryRunStrategy)
        strat.config = {"dry_run_wallet": 200.0, "dry_run": True, "trading_mode": "spot", "fee": 0.001, "exchange": {"pair_whitelist": ["BTC/USDT"]}}
        strat.dp = SimpleNamespace(runmode=RunMode.DRY_RUN, current_whitelist=lambda: ["BTC/USDT"])

        # 1. bot_loop_start: поллинг раз в 30 сек только при hybrid + risk_ready
        class _Resp(io.BytesIO):
            status = 200

        t0 = datetime(2026, 12, 10, 0, 10, tzinfo=timezone.utc)
        ready_adm = b'{"state":"ready","risk_ready":true,"kill_switch_active":false,"operator_entries_enabled":true}'
        kill_adm = b'{"state":"blocked","risk_ready":false,"kill_switch_active":true,"operator_entries_enabled":false}'

        strat._fetch_runtime_settings = lambda: {"ai_signal_mode": "confluence"}
        strat._refresh_news_exit_cache = lambda *_: None
        strat.bot_loop_start(t0)
        self.assertTrue(strat.process_only_new_candles)

        strat._fetch_runtime_settings = lambda: {"ai_signal_mode": "hybrid"}
        with patch("MultiSleeveDryRunStrategy.Trade.get_trades_proxy", return_value=[]), \
             patch("MultiSleeveDryRunStrategy.reconcile_ai_signal_claims"), \
             patch("MultiSleeveDryRunStrategy.urllib.request.urlopen", side_effect=lambda *_a, **_k: _Resp(ready_adm)):
            strat.bot_loop_start(t0)
            self.assertFalse(strat.process_only_new_candles)
            strat.bot_loop_start(t0 + timedelta(seconds=10))
            self.assertTrue(strat.process_only_new_candles)
            strat.bot_loop_start(t0 + timedelta(seconds=31))
            self.assertFalse(strat.process_only_new_candles)

        with patch("MultiSleeveDryRunStrategy.Trade.get_trades_proxy", return_value=[]), \
             patch("MultiSleeveDryRunStrategy.reconcile_ai_signal_claims"), \
             patch("MultiSleeveDryRunStrategy.urllib.request.urlopen", side_effect=lambda *_a, **_k: _Resp(kill_adm)):
            strat.bot_loop_start(t0 + timedelta(seconds=35))
            self.assertTrue(strat.process_only_new_candles)
            self.assertIsNone(strat._last_signal_poll_at)

        # 2. populate_entry_trend: s5_ai_direct открывает ai_158 при отсутствии техсигнала, но НЕ перебивает s1..s4
        candle_start = pd.Timestamp.now(tz="UTC").floor("4h") - pd.Timedelta(hours=4)
        base_df = pd.DataFrame({
            "date": [candle_start], "open": [50000.0], "high": [50500.0], "low": [49800.0], "close": [50400.0], "volume": [100.0],
            "sweep_ctx": [0], "breadth_complete": [True], "btc_1d_bull_200": [0.0], "sweep_breadth": [0],
            "eff_breadth_req": [4], "atr_pct": [0.025], "donch_sig": [0], "turnover_24h_est": [600_000_000.0],
            "shock_any_24h": [0], "conf_tech_score": [0], "conf_anchor": [0], "conf_trend_led": [0],
        })
        now_utc = datetime.now(timezone.utc)
        good_gate = {
            "allowed": True, "mode": "hybrid", "signal_triggered": True, "analysis_id": 158,
            "analysis_action": "BUY",
            "analysis_created_at": (now_utc - timedelta(minutes=2)).isoformat(),
            "analysis_expires_at": (now_utc + timedelta(minutes=15)).isoformat(),
            "market_spread_pct": 0.01, "market_volume_24h_usdt": 600_000_000.0,
        }
        strat._fetch_ai_signal_gate = lambda pair, entry_type="technical": good_gate if entry_type == "ai" else {"allowed": True, "mode": "hybrid", "ai_score_delta": 0}
        strat._ai_signal_used = lambda *_: False
        strat._record_ai_gate_rejection = lambda *a, **k: None
        sleeve_inserts = []
        strat._record_sleeve_signal = lambda **kw: sleeve_inserts.append(kw)

        with patch("MultiSleeveDryRunStrategy.Trade.get_trades_proxy", return_value=[]):
            res_ai = strat.populate_entry_trend(base_df.copy(), {"pair": "BTC/USDT"})
        self.assertEqual(int(res_ai.iloc[-1]["enter_long"]), 1)
        self.assertEqual(res_ai.iloc[-1]["enter_tag"], "ai_158")

        # Повторный AI-сигнал блокируется
        strat._ai_signal_used = lambda *_: True
        with patch("MultiSleeveDryRunStrategy.Trade.get_trades_proxy", return_value=[]):
            res_used = strat.populate_entry_trend(base_df.copy(), {"pair": "BTC/USDT"})
        self.assertEqual(int(res_used.iloc[-1]["enter_long"]), 0)

        # Лимит 2 слотов в s5_ai_direct блокирует 3-й вход
        strat._ai_signal_used = lambda *_: False
        two_ai_trades = [
            SimpleNamespace(enter_tag="ai_126", is_open=True, stake_amount=10.0, close_profit_abs=0.0),
            SimpleNamespace(enter_tag="ai_132", is_open=True, stake_amount=10.0, close_profit_abs=0.0),
        ]
        with patch("MultiSleeveDryRunStrategy.Trade.get_trades_proxy", return_value=two_ai_trades):
            res_cap = strat.populate_entry_trend(base_df.copy(), {"pair": "BTC/USDT"})
        self.assertEqual(int(res_cap.iloc[-1]["enter_long"]), 0)

        # При наличии технического сигнала s1_sweep_4h AI-рукав не перебивает его
        tech_df = base_df.copy()
        tech_df["sweep_ctx"] = 1
        tech_df["sweep_breadth"] = 5
        with patch("MultiSleeveDryRunStrategy.Trade.get_trades_proxy", return_value=[]):
            res_tech = strat.populate_entry_trend(tech_df, {"pair": "BTC/USDT"})
        self.assertEqual(int(res_tech.iloc[-1]["enter_long"]), 1)
        self.assertEqual(res_tech.iloc[-1]["enter_tag"], "s1_sweep_4h")

        # Если s3 (conf_tech_score=4) отклонён AI delta=-1 / allowed=False, s3_conf_4h не должен утечь на last_idx
        vetoed_s3_df = base_df.copy()
        vetoed_s3_df["conf_anchor"] = 1
        vetoed_s3_df["conf_tech_score"] = 4
        strat._fetch_ai_signal_gate = lambda pair, entry_type="technical": (
            {"allowed": False, "mode": "hybrid", "reason": "veto"}
            if entry_type == "technical"
            else {"allowed": False, "mode": "hybrid", "signal_triggered": False}
        )
        with patch("MultiSleeveDryRunStrategy.Trade.get_trades_proxy", return_value=[]):
            res_vetoed = strat.populate_entry_trend(vetoed_s3_df, {"pair": "BTC/USDT"})
        self.assertEqual(int(res_vetoed.iloc[-1]["enter_long"]), 0)
        self.assertEqual(str(res_vetoed.iloc[-1]["enter_tag"] or ""), "")
        strat._fetch_ai_signal_gate = lambda pair, entry_type="technical": good_gate if entry_type == "ai" else {"allowed": True, "mode": "hybrid", "ai_score_delta": 0}

        # 3. confirm_trade_entry для ai_158: R:R fail / mismatch / успех + claim
        strat._fetch_risk_context = lambda: {}
        strat._last_closed_4h_candle_ts = lambda *_: candle_start.to_pydatetime() + timedelta(hours=4)
        strat._executable_order_amount = lambda p, amt, _ctx: amt
        strat._local_wallets_for_fingerprint = lambda: {"USDT": {"free": 200.0, "used": 0.0, "balance": 200.0}}
        strat._local_trades_for_fingerprint = lambda _t: []
        recorded_decisions = []
        strat._record_entry_decision = lambda **kw: recorded_decisions.append(kw)
        claimed_ids = []
        strat._claim_ai_signal = lambda pair, aid: (claimed_ids.append((pair, aid)) or True)
        strat._execution_rr_allowed = lambda *a: False

        with patch("MultiSleeveDryRunStrategy.Trade.get_trades_proxy", return_value=[]), \
             patch("MultiSleeveDryRunStrategy.Trade.get_open_trades", return_value=[]), \
             patch("MultiSleeveDryRunStrategy.evaluate_precomputed_entry_risk", return_value=(True, [], 1)):
            ok_rr_fail = strat.confirm_trade_entry("BTC/USDT", "limit", 0.0002, 50000.0, "GTC", now_utc, "ai_158", "long")
            self.assertFalse(ok_rr_fail)
            self.assertEqual(claimed_ids, [])
            self.assertIn("R:R", recorded_decisions[-1]["reasons"][0])

            strat._execution_rr_allowed = lambda *a: True
            ok_mismatch = strat.confirm_trade_entry("BTC/USDT", "limit", 0.0002, 50000.0, "GTC", now_utc, "ai_999", "long")
            self.assertFalse(ok_mismatch)
            self.assertEqual(claimed_ids, [])

            ok_pass = strat.confirm_trade_entry("BTC/USDT", "limit", 0.0002, 50000.0, "GTC", now_utc, "ai_158", "long")
            self.assertTrue(ok_pass)
            self.assertEqual(claimed_ids, [("BTC/USDT", 158)])

    def test_indicator_cache_and_sleeve_signal_dedup(self) -> None:
        try:
            from MultiSleeveDryRunStrategy import MultiSleeveDryRunStrategy
            from freqtrade.enums import RunMode
        except Exception as exc:
            self.skipTest(f"freqtrade not available in host python: {exc}")

        strat = object.__new__(MultiSleeveDryRunStrategy)
        dates = pd.date_range("2026-12-01", periods=30, freq="4h", tz="UTC")
        btc_df = pd.DataFrame({"date": dates, "open": 50000.0, "high": 50200.0, "low": 49800.0, "close": 50100.0, "volume": 100.0})
        daily_dates = pd.date_range("2026-11-10", periods=30, freq="1D", tz="UTC")
        btc_1d = pd.DataFrame({"date": daily_dates, "open": 50000.0, "high": 50500.0, "low": 49500.0, "close": 50000.0, "volume": 1000.0})

        class _DP:
            runmode = RunMode.DRY_RUN
            def __init__(self):
                self.btc_df = btc_df
                self.btc_1d = btc_1d
            def current_whitelist(self):
                return ["BTC/USDT"]
            def get_pair_dataframe(self, pair, timeframe):
                return self.btc_1d if timeframe == "1d" else self.btc_df

        dp = _DP()
        strat.dp = dp
        calls = 0

        def _fake_compute(df, meta):
            nonlocal calls
            calls += 1
            out = df.copy()
            out["marker"] = calls
            return out

        strat._compute_multisleeve_indicators = _fake_compute
        r1 = strat.populate_indicators(btc_df.copy(), {"pair": "BTC/USDT"})
        r1["marker"] = -1
        r2 = strat.populate_indicators(btc_df.copy(), {"pair": "BTC/USDT"})
        self.assertEqual(calls, 1)
        self.assertTrue((r2["marker"] == 1).all())

        # Новая свеча инвалидирует кэш
        dp.btc_df = pd.concat([btc_df, pd.DataFrame({
            "date": [dates[-1] + pd.Timedelta(hours=4)],
            "open": [50100.0], "high": [50300.0], "low": [50000.0], "close": [50200.0], "volume": [120.0],
        })], ignore_index=True)
        r3 = strat.populate_indicators(dp.btc_df.copy(), {"pair": "BTC/USDT"})
        self.assertEqual(calls, 2)
        self.assertTrue((r3["marker"] == 2).all())

        # Дедупликация _record_sleeve_signal
        executed = []
        class _Conn:
            def __enter__(self): return self
            def __exit__(self, *a): return None
            def execute(self, stmt, params): executed.append(params)
        fake_bind = SimpleNamespace(begin=lambda: _Conn())
        with patch("MultiSleeveDryRunStrategy.Trade.session", SimpleNamespace(get_bind=lambda: fake_bind), create=True):
            ts = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
            strat._record_sleeve_signal(sleeve="s5_ai_direct", pair="BTC/USDT", candle_ts=ts, taken=True, reason="Выбран AI-рукав (ai_158)", dedup_key="ai_158:taken")
            strat._record_sleeve_signal(sleeve="s5_ai_direct", pair="BTC/USDT", candle_ts=ts, taken=True, reason="Выбран AI-рукав (ai_158)", dedup_key="ai_158:taken")
        self.assertEqual(len(executed), 1)

    def test_multisleeve_20pair_prefix_invariance_causality(self) -> None:
        try:
            from MultiSleeveDryRunStrategy import MultiSleeveDryRunStrategy
        except Exception as exc:
            self.skipTest(f"freqtrade not available in host python: {exc}")

        data_dir = Path("/freqtrade/user_data/data/bybit_micro_v2")
        if not data_dir.is_dir():
            data_dir = ROOT / "services/freqtrade/user_data/data/bybit_micro_v2"
        if not data_dir.is_dir():
            self.skipTest("OHLCV dataset directory not present")

        pairs = [
            "BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT",
            "ADA/USDT", "LINK/USDT", "AVAX/USDT", "LTC/USDT", "SUI/USDT",
            "NEAR/USDT", "TRX/USDT", "OP/USDT", "UNI/USDT", "BNB/USDT",
            "DOT/USDT", "FIL/USDT", "BCH/USDT", "XLM/USDT", "ICP/USDT",
        ]
        dfs = {p: pd.read_feather(data_dir / f"{p.replace('/', '_')}-4h.feather") for p in pairs}
        btc_1d = pd.read_feather(data_dir / "BTC_USDT-1d.feather")
        cutoff = pd.Timestamp("2026-06-15 00:00:00+00:00")

        class FakeDP:
            runmode = None
            def __init__(self, m, d):
                self._m, self._d = m, d
            def current_whitelist(self):
                return list(self._m.keys())
            def get_pair_dataframe(self, pair, timeframe):
                return self._d if timeframe == "1d" else self._m[pair]

        s_full = MultiSleeveDryRunStrategy({})
        s_full.dp = FakeDP(dfs, btc_1d)
        f_df = s_full.populate_entry_trend(
            s_full.populate_indicators(dfs["BTC/USDT"].copy(), {"pair": "BTC/USDT"}),
            {"pair": "BTC/USDT"},
        )

        dfs_pref = {p: df[df["date"] <= cutoff].copy() for p, df in dfs.items()}
        s_pref = MultiSleeveDryRunStrategy({})
        s_pref.dp = FakeDP(dfs_pref, btc_1d[btc_1d["date"] <= cutoff].copy())
        p_df = s_pref.populate_entry_trend(
            s_pref.populate_indicators(dfs_pref["BTC/USDT"].copy(), {"pair": "BTC/USDT"}),
            {"pair": "BTC/USDT"},
        )

        sub_f = f_df[f_df["date"] <= cutoff].reset_index(drop=True)
        sub_p = p_df.reset_index(drop=True)
        for col in ("turnover_24h_est", "shock_any_24h", "conf_tech_score", "conf_anchor", "conf_trend_led", "enter_long"):
            a = pd.to_numeric(sub_f[col], errors="coerce").to_numpy()
            b = pd.to_numeric(sub_p[col], errors="coerce").to_numpy()
            self.assertTrue(np.all(np.isclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)), msg=f"Leakage in {col}")
        self.assertTrue((sub_f["enter_tag"].fillna("") == sub_p["enter_tag"].fillna("")).all())


if __name__ == "__main__":
    unittest.main()
