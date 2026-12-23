from __future__ import annotations

import secrets

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from tradeai_backend.auth import (
    create_session_token,
    hash_password,
    verify_password,
    verify_session_token,
)
from tradeai_backend.main import app


def test_backend_exposes_no_trading_mutation_routes() -> None:
    """Backend не содержит маршрутов размещения/отмены ордеров или включения live."""
    allowed_mutations = {
        ("/api/v1/auth/login", "POST"),
        ("/api/v1/auth/logout", "POST"),
        ("/api/v1/settings", "PATCH"),
        ("/api/v1/scanner/run", "POST"),
        ("/api/v1/ai/quota/policy", "PATCH"),
        ("/api/v1/ai/analyze/{symbol:path}", "POST"),
        ("/api/v1/ai/chat/sessions", "POST"),
        ("/api/v1/ai/chat/sessions/{session_id}/messages", "POST"),
    }
    mutating_methods = {"POST", "PUT", "PATCH", "DELETE"}
    for route in app.routes:
        if isinstance(route, APIRoute):
            for method in mutating_methods.intersection(route.methods or set()):
                assert (route.path, method) in allowed_mutations, (
                    f"Неожиданный мутирующий маршрут: {method} {route.path}"
                )


def test_scrypt_password_hashing_and_verification() -> None:
    sample_pass = secrets.token_hex(12)
    other_pass = secrets.token_hex(12)
    hashed = hash_password(sample_pass)
    assert hashed.startswith("scrypt:16384:8:1:")
    assert verify_password(sample_pass, hashed) is True
    assert verify_password(other_pass, hashed) is False
    assert verify_password(sample_pass, "invalid_format") is False


def test_session_token_sign_and_verify() -> None:
    signing_key = secrets.token_hex(24)
    wrong_key = secrets.token_hex(24)
    token = create_session_token("test-operator", signing_key, ttl_seconds=60)
    assert verify_session_token(token, signing_key) == "test-operator"
    assert verify_session_token(token, wrong_key) is None
    assert verify_session_token(token + "x", signing_key) is None
    expired = create_session_token("test-operator", signing_key, ttl_seconds=-10)
    assert verify_session_token(expired, signing_key) is None


def test_settings_patch_requires_authentication() -> None:
    client = TestClient(app)
    resp = client.patch("/api/v1/settings", json={"kill_switch_active": True})
    assert resp.status_code == 401


def test_login_remember_me_sets_persistent_cookie(monkeypatch) -> None:
    from tradeai_backend import config as cfg_module

    test_user = "test-operator"
    test_pass = secrets.token_hex(12)
    pw_hash = hash_password(test_pass)
    monkeypatch.setattr(cfg_module.settings, "auth_username", test_user)
    monkeypatch.setattr(cfg_module.settings, "auth_password_hash", pw_hash)
    monkeypatch.setattr(cfg_module.settings, "auth_session_secret", secrets.token_hex(24))

    client = TestClient(app)

    r_persist = client.post(
        "/api/v1/auth/login",
        json={"username": test_user, "password": test_pass, "remember_me": True},
    )
    assert r_persist.status_code == 200
    cookie_hdr = r_persist.headers.get("set-cookie", "")
    assert "Max-Age=2592000" in cookie_hdr
    assert "HttpOnly" in cookie_hdr

    r_session = client.post(
        "/api/v1/auth/login",
        json={"username": test_user, "password": test_pass, "remember_me": False},
    )
    assert r_session.status_code == 200
    session_hdr = r_session.headers.get("set-cookie", "")
    assert "Max-Age=" not in session_hdr
    assert "HttpOnly" in session_hdr


def test_market_candles_rejects_non_whitelist_pair_and_bad_timeframe(monkeypatch) -> None:
    from tradeai_backend import main as main_module
    from tradeai_shared.config_guard import SafetyReport

    fake_report = SafetyReport(
        ok=True,
        environment="dry_run",
        dry_run=True,
        trading_mode="spot",
        exchange_name="bybit",
        pair_whitelist=["BTC/USDT", "ETH/USDT"],
        live_keys_present=False,
        errors=[],
    )
    monkeypatch.setattr(main_module, "_load_safety_state", lambda: ({}, fake_report))
    client = TestClient(app)

    r_bad_pair = client.get("/api/v1/market/candles", params={"pair": "UNKNOWN/USDT", "timeframe": "4h"})
    assert r_bad_pair.status_code == 400

    r_bad_tf = client.get("/api/v1/market/candles", params={"pair": "BTC/USDT", "timeframe": "1m"})
    assert r_bad_tf.status_code == 400


def test_candle_momentum_score_accumulates_through_zero() -> None:
    from tradeai_backend.clients.freqtrade_ro import compute_candle_momentum_score

    # 3 зелёных свечи -> +3
    up3 = [{"open": 100.0, "close": 101.0}] * 3
    score, chg = compute_candle_momentum_score(up3, window=8)
    assert score == 3
    assert chg == 1.0

    # 3 зелёных + 3 красных -> вернулись точно в 0 (дефолтный серый)
    back_to_zero = [{"open": 100.0, "close": 101.0}] * 3 + [{"open": 101.0, "close": 100.0}] * 3
    score_z, _ = compute_candle_momentum_score(back_to_zero, window=8)
    assert score_z == 0

    # 2 зелёных + 5 красных -> погасили +2 до 0 и накопили -3
    into_red = [{"open": 100.0, "close": 101.0}] * 2 + [{"open": 101.0, "close": 99.0}] * 5
    score_r, _ = compute_candle_momentum_score(into_red, window=8)
    assert score_r == -3

    # Флэт (±0.05%) -> остаётся 0
    flat = [{"open": 100.0, "close": 100.04}, {"open": 100.04, "close": 100.0}]
    score_f, _ = compute_candle_momentum_score(flat, window=8)
    assert score_f == 0


def _bybit_kline_response(url: str, rows: list[list[str]]) -> "httpx.Response":
    import httpx

    return httpx.Response(
        200,
        json={"retCode": 0, "retMsg": "OK", "result": {"list": rows}},
        request=httpx.Request("GET", url),
    )


def test_fetch_bybit_candles_retries_after_timeout(monkeypatch) -> None:
    import asyncio
    import httpx
    from tradeai_backend.clients import freqtrade_ro

    freqtrade_ro.reset_market_caches()
    calls = 0

    class FakeClient:
        is_closed = False

        async def get(self, url: str, params: dict[str, str] | None = None) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise httpx.ConnectTimeout("dns stall")
            return _bybit_kline_response(
                url,
                [
                    ["1700014400000", "105.0", "108.0", "104.0", "107.0", "12.5"],
                    ["1700000000000", "100.0", "106.0", "99.0", "105.0", "10.0"],
                ],
            )

    monkeypatch.setattr(freqtrade_ro, "_get_bybit_client", lambda: FakeClient())
    try:
        res = asyncio.run(freqtrade_ro.fetch_bybit_candles("BTC/USDT", "4h", limit=20))
        assert calls == 2
        assert res["pair"] == "BTC/USDT"
        assert res["last_price"] == 107.0
        assert [c["time"] for c in res["candles"]] == [1700000000, 1700014400]
    finally:
        freqtrade_ro.reset_market_caches()


def test_fetch_bybit_candles_falls_back_to_stale_cache_on_error(monkeypatch) -> None:
    import asyncio
    import time
    import httpx
    from tradeai_backend.clients import freqtrade_ro

    freqtrade_ro.reset_market_caches()
    should_fail = False

    class FakeClient:
        is_closed = False

        async def get(self, url: str, params: dict[str, str] | None = None) -> httpx.Response:
            if should_fail:
                raise httpx.ConnectTimeout("dns stall")
            return _bybit_kline_response(
                url,
                [
                    ["1700014400000", "200.0", "210.0", "195.0", "205.0", "15.0"],
                    ["1700000000000", "190.0", "202.0", "188.0", "200.0", "11.0"],
                ],
            )

    monkeypatch.setattr(freqtrade_ro, "_get_bybit_client", lambda: FakeClient())
    try:
        first = asyncio.run(freqtrade_ro.fetch_bybit_candles("BTC/USDT", "4h", limit=20))
        cache_key = ("BTC/USDT", "4h", 20)
        ts_mono, cached_payload = freqtrade_ro._CANDLES_CACHE[cache_key]
        freqtrade_ro._CANDLES_CACHE[cache_key] = (
            ts_mono - (freqtrade_ro._CANDLES_CACHE_TTL_SECS + 5.0),
            cached_payload,
        )
        assert (time.monotonic() - freqtrade_ro._CANDLES_CACHE[cache_key][0]) < freqtrade_ro._CANDLES_STALE_MAX_AGE_SECS

        should_fail = True
        fallback = asyncio.run(freqtrade_ro.fetch_bybit_candles("BTC/USDT", "4h", limit=20))
        assert fallback["updated_at"] == first["updated_at"]
        assert fallback["last_price"] == 205.0
    finally:
        freqtrade_ro.reset_market_caches()


def test_fetch_bybit_candles_deduplicates_concurrent_requests(monkeypatch) -> None:
    import asyncio
    import httpx
    from tradeai_backend.clients import freqtrade_ro

    freqtrade_ro.reset_market_caches()
    calls = 0

    class FakeClient:
        is_closed = False

        async def get(self, url: str, params: dict[str, str] | None = None) -> httpx.Response:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.05)
            return _bybit_kline_response(
                url,
                [
                    ["1700014400000", "300.0", "310.0", "298.0", "308.0", "20.0"],
                    ["1700000000000", "295.0", "305.0", "290.0", "300.0", "18.0"],
                ],
            )

    monkeypatch.setattr(freqtrade_ro, "_get_bybit_client", lambda: FakeClient())

    async def _run() -> list[dict]:
        return await asyncio.gather(
            freqtrade_ro.fetch_bybit_candles("BTC/USDT", "4h", limit=20),
            freqtrade_ro.fetch_bybit_candles("BTC/USDT", "4h", limit=20),
            freqtrade_ro.fetch_bybit_candles("BTC/USDT", "4h", limit=20),
        )

    try:
        results = asyncio.run(_run())
        assert calls == 1
        assert len(results) == 3
        assert results[0] == results[1] == results[2]
        assert results[0]["last_price"] == 308.0
    finally:
        freqtrade_ro.reset_market_caches()


def test_fetch_bybit_market_pulse_skips_empty_cache_and_preserves_previous_values(
    monkeypatch,
) -> None:
    import asyncio
    import httpx
    from tradeai_backend.clients import freqtrade_ro

    freqtrade_ro.reset_market_caches()
    pairs = ["BTC/USDT", "ETH/USDT"]
    mode = "all_fail"
    calls = 0

    class FakeClient:
        is_closed = False

        async def get(self, url: str, params: dict[str, str] | None = None) -> httpx.Response:
            nonlocal calls
            calls += 1
            sym = (params or {}).get("symbol", "")
            if mode == "all_fail":
                raise httpx.ConnectTimeout("dns stall")
            if mode == "eth_fail" and sym == "ETHUSDT":
                raise httpx.ConnectTimeout("eth timeout")
            if sym == "BTCUSDT":
                close_price = "110.0" if mode == "eth_fail" else "104.0"
                return _bybit_kline_response(
                    url,
                    [
                        ["1700014400000", "102.0", "112.0", "101.0", close_price, "10.0"],
                        ["1700000000000", "100.0", "103.0", "99.0", "102.0", "10.0"],
                    ],
                )
            return _bybit_kline_response(
                url,
                [
                    ["1700014400000", "204.0", "208.0", "203.0", "206.0", "10.0"],
                    ["1700000000000", "200.0", "205.0", "199.0", "204.0", "10.0"],
                ],
            )

    monkeypatch.setattr(freqtrade_ro, "_get_bybit_client", lambda: FakeClient())
    try:
        # Сценарий A: все пары упали -> пустой ответ не кэшируется, восстановление работает сразу.
        res_fail = asyncio.run(freqtrade_ro.fetch_bybit_market_pulse(pairs, timeframe="4h", window=8))
        assert all(item["change_pct"] is None for item in res_fail["items"])
        assert len(freqtrade_ro._PULSE_CACHE) == 0

        calls_before_recover = calls
        mode = "all_ok"
        res_ok = asyncio.run(freqtrade_ro.fetch_bybit_market_pulse(pairs, timeframe="4h", window=8))
        assert calls > calls_before_recover
        by_pair_ok = {it["pair"]: it for it in res_ok["items"]}
        assert by_pair_ok["BTC/USDT"]["change_pct"] == 4.0
        assert by_pair_ok["ETH/USDT"]["change_pct"] == 3.0

        # Сценарий B: после протухания TTL при падении ETH/USDT сохраняется прошлое значение ETH, а BTC обновляется.
        cache_key = (tuple(pairs), "4h", 8)
        ts_mono, ttl_secs, cached_payload = freqtrade_ro._PULSE_CACHE[cache_key]
        freqtrade_ro._PULSE_CACHE[cache_key] = (
            ts_mono - (ttl_secs + 5.0),
            ttl_secs,
            cached_payload,
        )

        mode = "eth_fail"
        res_partial = asyncio.run(
            freqtrade_ro.fetch_bybit_market_pulse(pairs, timeframe="4h", window=8)
        )
        by_pair_partial = {it["pair"]: it for it in res_partial["items"]}
        assert by_pair_partial["BTC/USDT"]["change_pct"] == 10.0
        assert by_pair_partial["ETH/USDT"]["change_pct"] == 3.0
    finally:
        freqtrade_ro.reset_market_caches()
