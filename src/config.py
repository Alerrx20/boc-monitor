"""Application configuration.

All settings are loaded from environment variables (or a .env file when using
python-dotenv).  Pydantic-settings validates types and raises ``ValidationError``
at startup if required fields are missing — before any network call is made.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralised application settings backed by environment variables.

    Required vars
    -------------
    DATABASE_URL     – asyncpg-compatible PostgreSQL DSN
    GEMINI_API_KEY   – Google AI Studio key (empty string → keyword-only mode)
    RESEND_API_KEY   – Resend.com API key
    BOC_TO_EMAIL     – recipient address for the digest email
    BOC_FROM_EMAIL   – sender address (must be a verified Resend domain)

    Optional vars (defaults shown)
    ------------------------------
    BOC_FEEDS        – comma-separated section names  (4 feeds)
    BOC_BASE_URL     – feed URL pattern with ``{section}`` placeholder
    LOG_LEVEL        – stdlib logging level name (default: INFO)
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Required ─────────────────────────────────────────────────────────────
    database_url: str
    gemini_api_key: str = ""  # empty → keyword-only mode, not an error
    resend_api_key: str
    boc_to_email: str
    boc_from_email: str = "BOC Monitor <boc@resend.dev>"

    # ── Feed configuration ────────────────────────────────────────────────────
    boc_feeds: str = (
        "disposiciones_generales,otras_resoluciones,anuncios,otros_anuncios"
    )
    boc_base_url: str = (
        "https://www.gobiernodecanarias.org/boc/feeds/capitulo/{section}.rss"
    )

    # ── AI / rate limiting ────────────────────────────────────────────────────
    gemini_model: str = "gemini-2.5-flash"
    gemini_rpm_limit: int = 15

    # ── HTTP / DB tuning ─────────────────────────────────────────────────────
    http_timeout: int = 30
    db_pool_size: int = 3

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = "INFO"

    # ── PV / renewables keyword list (MVP placeholder) ────────────────────────
    # Domain expert should replace this list with production keywords.
    keywords: list[str] = [
        "fotovoltaica",
        "fotovoltaico",
        "energía solar",
        "energía renovable",
        "energías renovables",
        "planta solar",
        "parque solar",
        "parque eólico",
        "aerogenerador",
        "instalación solar",
        "autoconsumo",
        "almacenamiento energético",
        "batería energía",
        "hidrógeno verde",
        "biomasa",
        "geotérmica",
        "termosolar",
        "concentración solar",
        "comunidad energética",
        "red eléctrica",
        "conexión a red",
        "evacuación eléctrica",
    ]

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        """Ensure log_level is a valid stdlib logging level name."""
        level = v.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(
                f"Invalid LOG_LEVEL '{v}'. "
                "Must be one of: DEBUG, INFO, WARNING, ERROR, CRITICAL"
            )
        return level

    @property
    def boc_feed_sections(self) -> list[str]:
        """Parsed list of BOC section names to monitor."""
        return [s.strip() for s in self.boc_feeds.split(",") if s.strip()]

    def feed_url(self, section: str) -> str:
        """Return the RSS feed URL for the given section name."""
        return self.boc_base_url.format(section=section)

    @property
    def logging_level(self) -> int:
        """Return the numeric logging level."""
        return logging.getLevelName(self.log_level)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton ``Settings`` instance.

    Call ``get_settings.cache_clear()`` in tests to reset between cases.
    """
    return Settings()
