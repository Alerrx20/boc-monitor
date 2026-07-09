"""Unit tests for src/config.py — Settings validation and helpers.

Uses ``unittest.mock.patch.dict(os.environ, {...})`` to control env vars.
The Settings constructor is called with ``_env_file=None`` in all cases to
prevent loading the developer's real ``.env`` file from disk.

Covers:
- Valid settings with all required env vars → Settings created successfully
- Missing DATABASE_URL → raises pydantic ValidationError
- Missing RESEND_API_KEY → raises pydantic ValidationError
- Missing BOC_TO_EMAIL → raises pydantic ValidationError
- gemini_api_key defaults to empty string (keyword-only mode, not an error)
- feed_url() method returns correct URL for a given section name
- boc_feed_sections property returns the expected list of section names
- Default values are correct (gemini_model, http_timeout, etc.)
- log_level validator rejects invalid values
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.config import Settings


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_REQUIRED_ENVS = {
    "DATABASE_URL": "postgresql+asyncpg://test:pw@localhost/testdb",
    "RESEND_API_KEY": "re_test_key",
    "BOC_TO_EMAIL": "recipient@example.com",
}

_FULL_ENVS = {
    **_REQUIRED_ENVS,
    "GEMINI_API_KEY": "gemini-test-key",
    "BOC_FROM_EMAIL": "BOC Monitor <boc@resend.dev>",
}


def _make_settings(**overrides: str) -> Settings:
    """Create a Settings instance from explicit keyword args, no .env file."""
    base = {
        "database_url": "postgresql+asyncpg://test:pw@localhost/testdb",
        "resend_api_key": "re_test_key",
        "boc_to_email": "recipient@example.com",
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Valid settings
# ---------------------------------------------------------------------------


class TestSettingsValid:
    def test_all_required_fields_creates_settings(self) -> None:
        """Settings with all required fields → object created without error."""
        settings = _make_settings()

        assert settings.database_url == "postgresql+asyncpg://test:pw@localhost/testdb"
        assert settings.resend_api_key == "re_test_key"
        assert settings.boc_to_email == "recipient@example.com"

    def test_gemini_api_key_defaults_to_empty_string(self) -> None:
        """GEMINI_API_KEY is optional — defaults to empty string (keyword-only mode)."""
        settings = _make_settings()

        assert settings.gemini_api_key == ""

    def test_explicit_gemini_api_key_is_stored(self) -> None:
        """Explicit GEMINI_API_KEY is stored correctly."""
        settings = _make_settings(gemini_api_key="my-api-key")

        assert settings.gemini_api_key == "my-api-key"

    def test_boc_from_email_has_default(self) -> None:
        """boc_from_email defaults to the expected domain alias."""
        settings = _make_settings()

        assert settings.boc_from_email == "BOC Monitor <boc@resend.dev>"


# ---------------------------------------------------------------------------
# Missing required env vars → ValidationError
# ---------------------------------------------------------------------------


class TestSettingsMissingRequired:
    def test_missing_database_url_raises_validation_error(self) -> None:
        """DATABASE_URL is required — omitting it raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(
                _env_file=None,  # type: ignore[call-arg]
                resend_api_key="re_test_key",
                boc_to_email="recipient@example.com",
            )

        errors = exc_info.value.errors()
        field_names = [str(e["loc"][0]) for e in errors]
        assert "database_url" in field_names

    def test_missing_resend_api_key_raises_validation_error(self) -> None:
        """RESEND_API_KEY is required — omitting it raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(
                _env_file=None,  # type: ignore[call-arg]
                database_url="postgresql+asyncpg://test:pw@localhost/testdb",
                boc_to_email="recipient@example.com",
            )

        errors = exc_info.value.errors()
        field_names = [str(e["loc"][0]) for e in errors]
        assert "resend_api_key" in field_names

    def test_missing_boc_to_email_raises_validation_error(self) -> None:
        """BOC_TO_EMAIL is required — omitting it raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(
                _env_file=None,  # type: ignore[call-arg]
                database_url="postgresql+asyncpg://test:pw@localhost/testdb",
                resend_api_key="re_test_key",
            )

        errors = exc_info.value.errors()
        field_names = [str(e["loc"][0]) for e in errors]
        assert "boc_to_email" in field_names

    def test_all_required_missing_raises_validation_error(self) -> None:
        """When all required fields are absent, ValidationError is raised."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValidationError):
                Settings(_env_file=None)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# feed_url() method
# ---------------------------------------------------------------------------


class TestSettingsFeedUrl:
    def test_feed_url_interpolates_section(self) -> None:
        """feed_url() returns the base URL with the section name substituted."""
        settings = _make_settings(
            boc_base_url="https://feeds.example.com/capitulo/{section}.rss"
        )

        url = settings.feed_url("disposiciones_generales")

        assert url == "https://feeds.example.com/capitulo/disposiciones_generales.rss"

    def test_feed_url_default_base_url(self) -> None:
        """Default boc_base_url produces the expected Canarias government URL."""
        settings = _make_settings()

        url = settings.feed_url("otras_resoluciones")

        assert "otras_resoluciones" in url
        assert url.endswith(".rss")

    def test_feed_url_different_sections(self) -> None:
        """feed_url() produces distinct URLs for different section names."""
        settings = _make_settings()

        url_a = settings.feed_url("anuncios")
        url_b = settings.feed_url("otros_anuncios")

        assert url_a != url_b
        assert "anuncios" in url_a
        assert "otros_anuncios" in url_b


# ---------------------------------------------------------------------------
# boc_feed_sections property
# ---------------------------------------------------------------------------


class TestSettingsBocFeedSections:
    def test_default_sections_returns_four_items(self) -> None:
        """Default boc_feeds string produces 4 section names."""
        settings = _make_settings()

        sections = settings.boc_feed_sections

        assert len(sections) == 4
        assert "disposiciones_generales" in sections
        assert "otras_resoluciones" in sections
        assert "anuncios" in sections
        assert "otros_anuncios" in sections

    def test_custom_sections_parsed_correctly(self) -> None:
        """Custom comma-separated boc_feeds is parsed into a list."""
        settings = _make_settings(boc_feeds="seccion_a,seccion_b,seccion_c")

        sections = settings.boc_feed_sections

        assert sections == ["seccion_a", "seccion_b", "seccion_c"]

    def test_sections_with_whitespace_are_stripped(self) -> None:
        """Whitespace around section names is stripped."""
        settings = _make_settings(boc_feeds="  seccion_a , seccion_b  ")

        sections = settings.boc_feed_sections

        assert sections == ["seccion_a", "seccion_b"]


# ---------------------------------------------------------------------------
# Default values
# ---------------------------------------------------------------------------


class TestSettingsDefaults:
    def test_gemini_model_default(self) -> None:
        """gemini_model defaults to 'gemini-2.5-flash'."""
        settings = _make_settings()

        assert settings.gemini_model == "gemini-2.5-flash"

    def test_http_timeout_default(self) -> None:
        """http_timeout defaults to 30 seconds."""
        settings = _make_settings()

        assert settings.http_timeout == 30

    def test_log_level_default(self) -> None:
        """log_level defaults to 'INFO'."""
        settings = _make_settings()

        assert settings.log_level == "INFO"

    def test_gemini_rpm_limit_default(self) -> None:
        """gemini_rpm_limit defaults to 15."""
        settings = _make_settings()

        assert settings.gemini_rpm_limit == 15

    def test_db_pool_size_default(self) -> None:
        """db_pool_size defaults to 3."""
        settings = _make_settings()

        assert settings.db_pool_size == 3

    def test_logging_level_property_returns_int(self) -> None:
        """logging_level property returns a numeric stdlib logging level."""
        import logging

        settings = _make_settings(log_level="WARNING")

        assert settings.logging_level == logging.WARNING

    def test_keywords_default_is_non_empty_list(self) -> None:
        """Default keywords list contains at least one PV-related term."""
        settings = _make_settings()

        assert isinstance(settings.keywords, list)
        assert len(settings.keywords) > 0
        assert "fotovoltaica" in settings.keywords


# ---------------------------------------------------------------------------
# log_level validator
# ---------------------------------------------------------------------------


class TestSettingsLogLevelValidator:
    @pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    def test_valid_log_levels_accepted(self, level: str) -> None:
        """Valid stdlib log level names are accepted (case-insensitive)."""
        settings = _make_settings(log_level=level)

        assert settings.log_level == level

    @pytest.mark.parametrize("level", ["debug", "info", "warning"])
    def test_lowercase_log_levels_normalised_to_uppercase(self, level: str) -> None:
        """Lowercase log levels are normalised to uppercase by the validator."""
        settings = _make_settings(log_level=level)

        assert settings.log_level == level.upper()

    def test_invalid_log_level_raises_validation_error(self) -> None:
        """An unrecognised log level name raises ValidationError."""
        with pytest.raises(ValidationError):
            _make_settings(log_level="VERBOSE")
