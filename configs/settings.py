"""
Central settings loaded from environment/.env.
Never import secrets directly — always go through this module.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TradingEnv(StrEnum):
    TESTNET = "testnet"
    DEMO = "demo"
    MAINNET = "mainnet"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="OFI_",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Environment profile ─────────────────────────────────────────────────
    env: TradingEnv = TradingEnv.DEMO

    # ── Exchange credentials ─────────────────────────────────────────────────
    bybit_api_key: SecretStr = SecretStr("")
    bybit_api_secret: SecretStr = SecretStr("")

    # ── Data ─────────────────────────────────────────────────────────────────
    tardis_api_key: SecretStr = SecretStr("")

    # ── Alerting ─────────────────────────────────────────────────────────────
    telegram_bot_token: SecretStr = SecretStr("")
    telegram_chat_id: str = ""

    # ── Risk limits (per-profile defaults; override via env vars) ───────────
    max_position_notional: float = 200.0  # USD
    daily_loss_limit: float = 80.0  # USD (2% of $4k)
    total_drawdown_kill: float = 400.0  # USD (10% of $4k)
    max_leverage: float = 2.0
    risk_per_trade: float = 0.005  # 0.5% of equity

    # ── Misc ─────────────────────────────────────────────────────────────────
    data_dir: str = "data/parquet"
    db_path: str = "ofi_experiments.db"

    @field_validator("env", mode="before")
    @classmethod
    def normalise_env(cls, v: str) -> str:
        return v.lower()

    @property
    def is_live(self) -> bool:
        return self.env == TradingEnv.MAINNET

    @property
    def is_demo(self) -> bool:
        return self.env == TradingEnv.DEMO

    @property
    def is_testnet(self) -> bool:
        return self.env == TradingEnv.TESTNET


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
