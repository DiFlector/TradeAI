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
