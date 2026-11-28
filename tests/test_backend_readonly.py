from __future__ import annotations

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
    hashed = hash_password("TestPassword!123")
    assert hashed.startswith("scrypt:16384:8:1:")
    assert verify_password("TestPassword!123", hashed) is True
    assert verify_password("WrongPassword", hashed) is False
    assert verify_password("TestPassword!123", "invalid_format") is False


def test_session_token_sign_and_verify() -> None:
    secret = "unit_test_secret_key_32_bytes_long"
    token = create_session_token("diflector", secret, ttl_seconds=60)
    assert verify_session_token(token, secret) == "diflector"
    assert verify_session_token(token, "wrong_secret") is None
    assert verify_session_token(token + "x", secret) is None
    expired = create_session_token("diflector", secret, ttl_seconds=-10)
    assert verify_session_token(expired, secret) is None


def test_settings_patch_requires_authentication() -> None:
    client = TestClient(app)
    resp = client.patch("/api/v1/settings", json={"kill_switch_active": True})
    assert resp.status_code == 401
