from __future__ import annotations

from unittest.mock import patch

from tradeai_ai_worker import ai_analyzer, main as worker_main, market_scanner


def test_refresh_scan_before_analysis_succeeds_and_checks_watchlist() -> None:
    calls: list[str] = []

    def fake_scan(engine, *, config_path, timeframe):
        calls.append(f"scan:{config_path}:{timeframe}")
        return 101, [object()]

    def fake_watchlist(engine, *, timeframe):
        calls.append(f"watch:{timeframe}")
        return {"triggered": [], "invalidated": [], "expired": []}

    with (
        patch.object(market_scanner, "run_market_scan", side_effect=fake_scan),
        patch.object(ai_analyzer, "evaluate_active_watchlist", side_effect=fake_watchlist),
    ):
        ok = worker_main._refresh_scan_before_analysis(object(), config_path="/configs/dry_run/freqtrade.config.json", timeframe="4h")

    assert ok is True
    assert calls == [
        "scan:/configs/dry_run/freqtrade.config.json:4h",
        "watch:4h",
    ]


def test_refresh_scan_before_analysis_returns_false_on_empty_or_error() -> None:
    with (
        patch.object(market_scanner, "run_market_scan", return_value=(102, [])),
        patch.object(ai_analyzer, "evaluate_active_watchlist") as watch_mock,
    ):
        assert worker_main._refresh_scan_before_analysis(object(), config_path="/configs/c.json", timeframe="4h") is False
        watch_mock.assert_not_called()

    with (
        patch.object(market_scanner, "run_market_scan", side_effect=RuntimeError("bybit timeout")),
        patch.object(ai_analyzer, "evaluate_active_watchlist") as watch_mock,
    ):
        assert worker_main._refresh_scan_before_analysis(object(), config_path="/configs/c.json", timeframe="4h") is False
        watch_mock.assert_not_called()
