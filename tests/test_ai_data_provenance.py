from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from tradeai_ai_worker.market_scanner import closed_candles_quality
from tradeai_ai_worker.news_engine import _parse_pub_date, parse_rss_xml, classify_sentiment_and_impact
from tradeai_shared.analytics_schemas import AIAnalysisPayload
from tradeai_shared.ai_analysis_service import validate_analysis_risk
from tradeai_shared.market_freshness import snapshot_is_fresh


def sample_snapshot(now):
    close = datetime.fromtimestamp(int(now.timestamp()) // 14400 * 14400, timezone.utc)
    return {"timeframe": "4h", "price": 100, "spread_pct": 0.01, "volume_24h_usdt": 1000,
            "candle_close_at": close, "ticker_at": now - timedelta(seconds=2),
            "ticker_received_at": now - timedelta(seconds=1), "price_source": "bybit_ticker", "data_quality_valid": True}


def test_snapshot_rejects_missing_stale_future_or_mismatched_data():
    now = datetime.now(timezone.utc)
    base = sample_snapshot(now)
    assert snapshot_is_fresh(base, now, "4h")
    for changes in ({"data_quality_valid": False}, {"candle_close_at": None},
                    {"candle_close_at": base["candle_close_at"] - timedelta(hours=4)},
                    {"ticker_at": now - timedelta(minutes=21)},
                    {"ticker_received_at": now + timedelta(seconds=1)},
                    {"price_source": "closed_candle"}, {"price": float("nan")},
                    {"spread_pct": None}, {"timeframe": "1h"}):
        assert not snapshot_is_fresh({**base, **changes}, now, "4h")


def test_candles_must_be_contiguous_valid_and_fully_warmed_up():
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    dates = pd.date_range(end=now - timedelta(hours=4), periods=200, freq="4h")
    df = pd.DataFrame({"date": dates, "open": 100., "high": 102., "low": 98., "close": 101., "volume": 10.})
    assert closed_candles_quality(df, timeframe="4h", now_utc=now)
    assert not closed_candles_quality(df.iloc[:-1], timeframe="4h", now_utc=now)
    duplicate = df.copy(); duplicate.loc[100, "date"] = duplicate.loc[99, "date"]
    assert not closed_candles_quality(duplicate, timeframe="4h", now_utc=now)
    broken = df.copy(); broken.loc[100, "low"] = 103
    assert not closed_candles_quality(broken, timeframe="4h", now_utc=now)


@pytest.mark.parametrize("value", [None, "", "nonsense"])
def test_unknown_news_date_not_fabricated(value):
    assert _parse_pub_date(value) is None
    xml = b"<rss><channel><item><title>Bitcoin hack</title></item></channel></rss>"
    item = parse_rss_xml(xml, source="test")[0]
    assert item.published_at is None and not item.publication_time_verified


def test_invalid_watchlist_level_is_rejected():
    payload = AIAnalysisPayload(symbol="BTC/USDT", timestamp=datetime.now(timezone.utc), action="HOLD",
        confidence=0.5, market_regime="sideways", watch_entry_zone={"min_price": 90, "max_price": 100},
        invalidation_price=95, reasoning="test")
    ok, _ = validate_analysis_risk(payload, current_price=101)
    assert not ok


def test_explicit_negation_is_not_automatic_negative_veto():
    sentiment, impact = classify_sentiment_and_impact("Bitcoin was not hacked despite false claims")
    assert sentiment == "neutral"
    assert impact == "high"
