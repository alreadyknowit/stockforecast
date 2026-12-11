"""Load and validate YAML settings, ticker definitions, and environment secrets."""

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "configs"
SECRET_ENV_NAMES = (
    "FRED_API_KEY",
    "TIINGO_API_KEY",
    "FINNHUB_API_KEY",
    "SEC_USER_AGENT_EMAIL",
)


class ProjectSettings(BaseModel):
    """Validated project-wide settings."""

    model_config = ConfigDict(extra="forbid")

    window_weeks: int = Field(ge=0)
    warmup_weeks: int = Field(ge=0)
    horizon_weeks: int = Field(gt=0)
    data_dir: Path
    models_dir: Path
    lag_weeks_for_weight_learning: int = Field(ge=0)
    benchmarks: list[str] = Field(default_factory=lambda: ["SPY", "QQQ"])
    price_buffer_days: int = Field(default=14, ge=0)
    price_symbol_delay_seconds: float = Field(default=0.25, ge=0)
    edgar_history_days_before_grid: int = Field(default=800, ge=0)
    edgar_max_requests_per_second: float = Field(default=5, gt=0, le=5)
    fred_max_requests_per_second: float = Field(default=2, gt=0)
    macro_history_days_before_grid: int = Field(default=800, ge=0)
    finnhub_max_requests_per_minute: int = Field(default=30, gt=0, le=60)
    news_lookback_days_before_grid: int = Field(default=28, ge=0)
    news_window_days: int = Field(default=14, gt=0)
    # News windows ending more than this many days before today are recorded MISSING
    # without a request: the Finnhub free plan serves only about one year of history.
    news_max_history_days: int = Field(default=400, gt=0)
    # Finnhub company-news returns at most this many items per request; a one-day
    # window that returns this many is stored and recorded TRUNCATED (incomplete).
    news_per_request_cap: int = Field(default=250, gt=0)


class TickerConfig(BaseModel):
    """One configured ticker and its sector mapping."""

    model_config = ConfigDict(extra="forbid")

    ticker: str
    sector: str
    sector_etf: str
    # Optional company names matched as whole words (case-insensitive) when
    # deciding whether a news headline is about this ticker.
    aliases: list[str] = Field(default_factory=list)
    # Optional SEC CIKs, current first, then predecessors (after a change of SEC
    # registrant, e.g. a holding-company reorganization). EDGAR fetch reads every
    # listed CIK; universe check uses the first one with a 10-K. Empty: SEC map.
    ciks: list[str] = Field(default_factory=list)

    @field_validator("ciks", mode="before")
    @classmethod
    def _normalize_ciks(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("ciks must be a list")
        result = []
        for item in value:
            text = str(item).strip()
            if not text.isdigit() or len(text) > 10:
                raise ValueError(f"CIK {item!r} must be up to 10 digits")
            result.append(text.zfill(10))
        return result


class ResolvedConfig(BaseModel):
    """Validated settings, tickers, and API credentials."""

    settings: ProjectSettings
    tickers: list[TickerConfig]
    secrets: dict[str, SecretStr | None]

    def public_settings(self) -> dict[str, Any]:
        """Return display-safe settings with only secret presence exposed."""
        result = self.settings.model_dump(mode="json")
        result.update(
            {
                name: "set" if secret and secret.get_secret_value() else "not set"
                for name, secret in self.secrets.items()
            }
        )
        return result


def _read_yaml(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def load_settings(
    config_dir: Path | str | None = None,
    env_file: Path | str | None = None,
) -> ResolvedConfig:
    """Load the two YAML files and secrets from the process environment or .env."""
    resolved_config_dir = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
    resolved_env_file = Path(env_file) if env_file is not None else PROJECT_ROOT / ".env"
    load_dotenv(dotenv_path=resolved_env_file, override=False)

    settings = ProjectSettings.model_validate(_read_yaml(resolved_config_dir / "settings.yaml"))
    tickers = [
        TickerConfig.model_validate(item)
        for item in _read_yaml(resolved_config_dir / "tickers.yaml")
    ]
    return ResolvedConfig(
        settings=settings,
        tickers=tickers,
        secrets={
            name: SecretStr(value) if (value := os.getenv(name)) else None
            for name in SECRET_ENV_NAMES
        },
    )
