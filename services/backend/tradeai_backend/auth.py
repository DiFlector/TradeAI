from __future__ import annotations

import hashlib
import hmac
import time

SESSION_COOKIE_NAME = "tradeai_session"
SESSION_TTL_SECONDS = 24 * 60 * 60
SESSION_REMEMBER_TTL_SECONDS = 30 * 24 * 60 * 60


def hash_password(password: str, *, salt: str | None = None) -> str:
    """Хэширует пароль через scrypt в формате scrypt:N:r:p:salt:hex."""
    import secrets

    n, r, p = 16384, 8, 1
    actual_salt = salt or secrets.token_hex(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=actual_salt.encode("utf-8"),
        n=n,
        r=r,
        p=p,
        dklen=32,
    )
    return f"scrypt:{n}:{r}:{p}:{actual_salt}:{dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Безопасно проверяет пароль против сохранённого scrypt-хэша."""
    if not stored_hash:
        return False
    parts = stored_hash.split(":")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = parts[4]
        expected_hex = parts[5]
    except ValueError:
        return False

    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt.encode("utf-8"),
        n=n,
        r=r,
        p=p,
        dklen=32,
    )
    return hmac.compare_digest(dk.hex(), expected_hex)


def create_session_token(username: str, secret: str, *, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
    """Создаёт подписанный HMAC-SHA256 токен сессии вида username:expires_at:sig."""
    expires_at = int(time.time()) + ttl_seconds
    payload = f"{username}:{expires_at}"
    sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}:{sig}"


def verify_session_token(token: str | None, secret: str) -> str | None:
    """Проверяет подпись и срок действия токена. Возвращает username или None."""
    if not token or not secret:
        return None
    parts = token.split(":")
    if len(parts) != 3:
        return None
    username, exp_raw, provided_sig = parts
    try:
        expires_at = int(exp_raw)
    except ValueError:
        return None
    if expires_at < int(time.time()):
        return None

    payload = f"{username}:{exp_raw}"
    expected_sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        return None
    return username
