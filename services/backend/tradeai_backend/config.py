from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    tradeai_env: str = "dry_run"
    database_url: str = "postgresql+psycopg://backend_user:change_me_backend_db@postgres:5432/tradeai"
    freqtrade_config_path: str = "/configs/dry_run/freqtrade.config.json"
    freqtrade_api_url: str = "http://freqtrade:8080"
    freqtrade_api_username: str = ""
    freqtrade_api_password: str = ""
    root_path: str = ""
    cors_origins: str = "http://127.0.0.1:3000,http://localhost:3000,https://necrolich.ru"
    auth_username: str = "diflector"
    auth_password_hash: str = ""
    auth_session_secret: str = ""


settings = Settings()
