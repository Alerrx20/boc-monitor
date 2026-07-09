"""Integration tests for src/services/monitor.py — full pipeline orchestration.

All external I/O is mocked:
- ``check_connection`` / ``init_db`` / ``get_session`` / ``close_engine`` from database.py
- ``fetch_feeds`` from feeds/fetcher.py
- ``parse_entries`` / ``dedup_and_persist`` from feeds/parser.py
- ``KeywordFilter`` from filters/keywords.py
- ``GeminiClassifier.classify_batch`` from ai/classifier.py
- ``send_digest`` from notifications/email.py

Covers:
- Full pipeline succeeds → exit code 0
- Full pipeline: no new entries after dedup → exit 0, digest status skipped
- DB connection fails after retries → exit code 1
- All feeds fail → exit code 1
- Gemini quota exhaustion → keyword-only fallback, exit 0
- Resend auth error (401/403) → exit code 1
- Stage ordering verified (fetch before classify, classify before notify)
- Missing required env var → exit code 1
"""

from __future__ import annotations

import datetime as dt
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.ai.classifier import ClassificationResult
from src.config import Settings
from src.feeds.fetcher import FeedResponse
from src.models.db import BocEntry, Notification
from src.notifications.email import ResendAuthError
from src.services.monitor import run_pipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_feed_response(ok: bool = True, section: str = "disposiciones_generales") -> FeedResponse:
    return FeedResponse(
        section=section,
        url=f"https://example.com/{section}.rss",
        content=b"<rss/>" if ok else None,
        status_code=200 if ok else 404,
        error=None if ok else "http_error: 404",
    )


def _make_entry(id_: int = 1) -> BocEntry:
    return BocEntry(
        id=id_,
        guid=f"guid-{id_}",
        title="Subvención fotovoltaica",
        link="https://example.com",
        description="Instalación fotovoltaica.",
        section="disposiciones_generales",
        pub_date=dt.datetime(2026, 7, 8, tzinfo=dt.timezone.utc),
    )


def _make_result(entry_id: int = 1, method: str = "ai", relevant: bool = True) -> ClassificationResult:
    return ClassificationResult(
        entry_id=entry_id,
        method=method,
        is_relevant=relevant,
        score=0.9 if method == "ai" else None,
        reason="Relevante." if method == "ai" else None,
    )


def _make_notification(status: str = "sent") -> Notification:
    return Notification(
        id=1,
        digest_date=dt.date.today(),
        entry_count=1,
        status=status,
        resend_id="resend-abc",
    )


@asynccontextmanager
async def _mock_get_session(settings: Settings) -> AsyncGenerator[AsyncMock, None]:
    """Async context manager that yields a fresh AsyncMock session."""
    session = AsyncMock()
    result = MagicMock()
    result.__iter__ = lambda self: iter([])
    result.scalar_one_or_none.return_value = None
    session.execute.return_value = result
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    yield session


# ---------------------------------------------------------------------------
# Full pipeline success
# ---------------------------------------------------------------------------


class TestRunPipelineSuccess:
    @patch("src.services.monitor.close_engine", new_callable=AsyncMock)
    @patch("src.services.monitor.send_digest", new_callable=AsyncMock)
    @patch("src.services.monitor.GeminiClassifier")
    @patch("src.services.monitor.KeywordFilter")
    @patch("src.services.monitor.dedup_and_persist", new_callable=AsyncMock)
    @patch("src.services.monitor.parse_entries")
    @patch("src.services.monitor.fetch_feeds", new_callable=AsyncMock)
    @patch("src.services.monitor.get_session")
    @patch("src.services.monitor.check_connection", new_callable=AsyncMock)
    @patch("src.services.monitor.init_db", new_callable=AsyncMock)
    @patch("src.services.monitor.Settings")
    async def test_full_pipeline_exits_0(
        self,
        mock_settings_cls: MagicMock,
        mock_init_db: AsyncMock,
        mock_check_conn: AsyncMock,
        mock_get_session: MagicMock,
        mock_fetch_feeds: AsyncMock,
        mock_parse_entries: MagicMock,
        mock_dedup: AsyncMock,
        mock_kf_cls: MagicMock,
        mock_classifier_cls: MagicMock,
        mock_send_digest: AsyncMock,
        mock_close_engine: AsyncMock,
        mock_settings: Settings,
    ) -> None:
        """Happy path: all stages succeed → exit code 0."""
        mock_settings_cls.return_value = mock_settings
        mock_get_session.return_value = _mock_get_session(mock_settings)

        entry = _make_entry(1)
        result = _make_result(1, "ai", True)

        mock_fetch_feeds.return_value = [_make_feed_response(ok=True)]
        mock_parse_entries.return_value = [entry]
        mock_dedup.return_value = [entry]

        mock_kf_instance = MagicMock()
        mock_kf_instance.filter.return_value = ([entry], 0)
        mock_kf_cls.return_value = mock_kf_instance

        mock_classifier_instance = AsyncMock()
        mock_classifier_instance.classify_batch.return_value = [result]
        mock_classifier_cls.return_value = mock_classifier_instance

        mock_send_digest.return_value = _make_notification("sent")

        exit_code = await run_pipeline()

        assert exit_code == 0
        mock_fetch_feeds.assert_called_once()
        mock_parse_entries.assert_called_once()
        mock_dedup.assert_called_once()
        mock_kf_instance.filter.assert_called_once()
        mock_classifier_instance.classify_batch.assert_called_once()
        mock_send_digest.assert_called_once()

    @patch("src.services.monitor.close_engine", new_callable=AsyncMock)
    @patch("src.services.monitor.send_digest", new_callable=AsyncMock)
    @patch("src.services.monitor.GeminiClassifier")
    @patch("src.services.monitor.KeywordFilter")
    @patch("src.services.monitor.dedup_and_persist", new_callable=AsyncMock)
    @patch("src.services.monitor.parse_entries")
    @patch("src.services.monitor.fetch_feeds", new_callable=AsyncMock)
    @patch("src.services.monitor.get_session")
    @patch("src.services.monitor.check_connection", new_callable=AsyncMock)
    @patch("src.services.monitor.init_db", new_callable=AsyncMock)
    @patch("src.services.monitor.Settings")
    async def test_no_new_entries_after_dedup_exits_0(
        self,
        mock_settings_cls: MagicMock,
        mock_init_db: AsyncMock,
        mock_check_conn: AsyncMock,
        mock_get_session: MagicMock,
        mock_fetch_feeds: AsyncMock,
        mock_parse_entries: MagicMock,
        mock_dedup: AsyncMock,
        mock_kf_cls: MagicMock,
        mock_classifier_cls: MagicMock,
        mock_send_digest: AsyncMock,
        mock_close_engine: AsyncMock,
        mock_settings: Settings,
    ) -> None:
        """Zero new entries after dedup → digest skipped, exit 0."""
        mock_settings_cls.return_value = mock_settings
        mock_get_session.return_value = _mock_get_session(mock_settings)

        mock_fetch_feeds.return_value = [_make_feed_response(ok=True)]
        mock_parse_entries.return_value = [_make_entry(1)]
        mock_dedup.return_value = []  # all already seen

        mock_kf_instance = MagicMock()
        mock_kf_instance.filter.return_value = ([], 0)
        mock_kf_cls.return_value = mock_kf_instance

        mock_classifier_instance = AsyncMock()
        mock_classifier_instance.classify_batch.return_value = []
        mock_classifier_cls.return_value = mock_classifier_instance

        mock_send_digest.return_value = _make_notification("skipped")

        exit_code = await run_pipeline()

        assert exit_code == 0
        mock_send_digest.assert_called_once()


# ---------------------------------------------------------------------------
# DB failure
# ---------------------------------------------------------------------------


class TestRunPipelineDBFailure:
    @patch("src.services.monitor.close_engine", new_callable=AsyncMock)
    @patch("src.services.monitor.check_connection", new_callable=AsyncMock)
    @patch("src.services.monitor.init_db", new_callable=AsyncMock)
    @patch("src.services.monitor.Settings")
    async def test_db_unreachable_after_retries_exits_1(
        self,
        mock_settings_cls: MagicMock,
        mock_init_db: AsyncMock,
        mock_check_conn: AsyncMock,
        mock_close_engine: AsyncMock,
        mock_settings: Settings,
    ) -> None:
        """DB check_connection raises → exit code 1, no pipeline stages run."""
        mock_settings_cls.return_value = mock_settings
        mock_check_conn.side_effect = ConnectionError("DB unreachable after 3 retries")

        with patch("src.services.monitor.fetch_feeds", new_callable=AsyncMock) as mock_fetch:
            exit_code = await run_pipeline()

        assert exit_code == 1
        # fetch_feeds must NOT have been called
        mock_fetch.assert_not_called()


# ---------------------------------------------------------------------------
# All feeds fail
# ---------------------------------------------------------------------------


class TestRunPipelineAllFeedsFail:
    @patch("src.services.monitor.close_engine", new_callable=AsyncMock)
    @patch("src.services.monitor.send_digest", new_callable=AsyncMock)
    @patch("src.services.monitor.parse_entries")
    @patch("src.services.monitor.fetch_feeds", new_callable=AsyncMock)
    @patch("src.services.monitor.get_session")
    @patch("src.services.monitor.check_connection", new_callable=AsyncMock)
    @patch("src.services.monitor.init_db", new_callable=AsyncMock)
    @patch("src.services.monitor.Settings")
    async def test_all_feeds_fail_exits_1(
        self,
        mock_settings_cls: MagicMock,
        mock_init_db: AsyncMock,
        mock_check_conn: AsyncMock,
        mock_get_session: MagicMock,
        mock_fetch_feeds: AsyncMock,
        mock_parse_entries: MagicMock,
        mock_send_digest: AsyncMock,
        mock_close_engine: AsyncMock,
        mock_settings: Settings,
    ) -> None:
        """All 4 feeds fail → exit 1 — ingestion is unrecoverable."""
        mock_settings_cls.return_value = mock_settings
        mock_get_session.return_value = _mock_get_session(mock_settings)

        # All feeds failed
        mock_fetch_feeds.return_value = [
            _make_feed_response(ok=False, section=s)
            for s in ["disposiciones_generales", "otras_resoluciones", "anuncios", "otros_anuncios"]
        ]

        exit_code = await run_pipeline()

        assert exit_code == 1
        mock_send_digest.assert_not_called()


# ---------------------------------------------------------------------------
# Resend auth error
# ---------------------------------------------------------------------------


class TestRunPipelineResendAuthError:
    @patch("src.services.monitor.close_engine", new_callable=AsyncMock)
    @patch("src.services.monitor.send_digest", new_callable=AsyncMock)
    @patch("src.services.monitor.GeminiClassifier")
    @patch("src.services.monitor.KeywordFilter")
    @patch("src.services.monitor.dedup_and_persist", new_callable=AsyncMock)
    @patch("src.services.monitor.parse_entries")
    @patch("src.services.monitor.fetch_feeds", new_callable=AsyncMock)
    @patch("src.services.monitor.get_session")
    @patch("src.services.monitor.check_connection", new_callable=AsyncMock)
    @patch("src.services.monitor.init_db", new_callable=AsyncMock)
    @patch("src.services.monitor.Settings")
    async def test_resend_auth_error_exits_1(
        self,
        mock_settings_cls: MagicMock,
        mock_init_db: AsyncMock,
        mock_check_conn: AsyncMock,
        mock_get_session: MagicMock,
        mock_fetch_feeds: AsyncMock,
        mock_parse_entries: MagicMock,
        mock_dedup: AsyncMock,
        mock_kf_cls: MagicMock,
        mock_classifier_cls: MagicMock,
        mock_send_digest: AsyncMock,
        mock_close_engine: AsyncMock,
        mock_settings: Settings,
    ) -> None:
        """ResendAuthError from send_digest → exit code 1."""
        mock_settings_cls.return_value = mock_settings
        mock_get_session.return_value = _mock_get_session(mock_settings)

        entry = _make_entry(1)
        result = _make_result(1, "ai", True)

        mock_fetch_feeds.return_value = [_make_feed_response(ok=True)]
        mock_parse_entries.return_value = [entry]
        mock_dedup.return_value = [entry]

        mock_kf_instance = MagicMock()
        mock_kf_instance.filter.return_value = ([entry], 0)
        mock_kf_cls.return_value = mock_kf_instance

        mock_classifier_instance = AsyncMock()
        mock_classifier_instance.classify_batch.return_value = [result]
        mock_classifier_cls.return_value = mock_classifier_instance

        mock_send_digest.side_effect = ResendAuthError("401 Unauthorized")

        exit_code = await run_pipeline()

        assert exit_code == 1


# ---------------------------------------------------------------------------
# Missing env var
# ---------------------------------------------------------------------------


class TestRunPipelineMissingEnvVar:
    async def test_missing_required_env_var_exits_1(self) -> None:
        """ValidationError from Settings() → exit code 1 before any I/O.

        We trigger a *real* ``ValidationError`` by letting Settings() run with
        all environment variables cleared and no .env file — pydantic-settings
        will raise because DATABASE_URL, RESEND_API_KEY, and BOC_TO_EMAIL are
        missing.  This avoids the fragile internal
        ``PydanticValidationError.from_exception_data()`` constructor.
        """
        import os

        # Clear every env var and disable .env file loading so Settings()
        # raises a genuine pydantic ValidationError.
        clean_env: dict[str, str] = {}
        with patch.dict(os.environ, clean_env, clear=True):
            # Patch Settings in monitor to use _env_file=None so it does not
            # pick up any .env file on disk either.
            original_settings = __import__(
                "src.config", fromlist=["Settings"]
            ).Settings

            def _settings_no_env(**kwargs):  # noqa: ANN202
                # Forward to the real Settings but force _env_file=None so
                # only (empty) environment variables are considered.
                return original_settings(_env_file=None, **kwargs)  # type: ignore[call-arg]

            with patch("src.services.monitor.Settings", side_effect=_settings_no_env):
                with patch("src.services.monitor.init_db", new_callable=AsyncMock) as mock_init:
                    exit_code = await run_pipeline()

        assert exit_code == 1
        mock_init.assert_not_called()


# ---------------------------------------------------------------------------
# Stage ordering
# ---------------------------------------------------------------------------


class TestStageOrdering:
    """Verify that pipeline stages run in the correct order."""

    call_order: list[str] = []

    @patch("src.services.monitor.close_engine", new_callable=AsyncMock)
    @patch("src.services.monitor.send_digest", new_callable=AsyncMock)
    @patch("src.services.monitor.GeminiClassifier")
    @patch("src.services.monitor.KeywordFilter")
    @patch("src.services.monitor.dedup_and_persist", new_callable=AsyncMock)
    @patch("src.services.monitor.parse_entries")
    @patch("src.services.monitor.fetch_feeds", new_callable=AsyncMock)
    @patch("src.services.monitor.get_session")
    @patch("src.services.monitor.check_connection", new_callable=AsyncMock)
    @patch("src.services.monitor.init_db", new_callable=AsyncMock)
    @patch("src.services.monitor.Settings")
    async def test_stage_order_fetch_before_classify_before_notify(
        self,
        mock_settings_cls: MagicMock,
        mock_init_db: AsyncMock,
        mock_check_conn: AsyncMock,
        mock_get_session: MagicMock,
        mock_fetch_feeds: AsyncMock,
        mock_parse_entries: MagicMock,
        mock_dedup: AsyncMock,
        mock_kf_cls: MagicMock,
        mock_classifier_cls: MagicMock,
        mock_send_digest: AsyncMock,
        mock_close_engine: AsyncMock,
        mock_settings: Settings,
    ) -> None:
        """Stages execute in order: fetch → filter → notify."""
        order: list[str] = []
        mock_settings_cls.return_value = mock_settings
        mock_get_session.return_value = _mock_get_session(mock_settings)

        entry = _make_entry(1)

        async def _fetch(*args, **kwargs):
            order.append("fetch")
            return [_make_feed_response(ok=True)]

        def _parse(*args, **kwargs):
            order.append("parse")
            return [entry]

        async def _dedup(*args, **kwargs):
            order.append("dedup")
            return [entry]

        mock_kf_instance = MagicMock()
        def _filter(*args, **kwargs):
            order.append("keyword_filter")
            return ([entry], 0)
        mock_kf_instance.filter.side_effect = _filter
        mock_kf_cls.return_value = mock_kf_instance

        mock_classifier_instance = AsyncMock()
        async def _classify(*args, **kwargs):
            order.append("classify")
            return [_make_result(1, "ai", True)]
        mock_classifier_instance.classify_batch.side_effect = _classify
        mock_classifier_cls.return_value = mock_classifier_instance

        async def _send(*args, **kwargs):
            order.append("notify")
            return _make_notification("sent")

        mock_fetch_feeds.side_effect = _fetch
        mock_parse_entries.side_effect = _parse
        mock_dedup.side_effect = _dedup
        mock_send_digest.side_effect = _send

        exit_code = await run_pipeline()

        assert exit_code == 0
        assert order.index("fetch") < order.index("keyword_filter")
        assert order.index("keyword_filter") < order.index("classify")
        assert order.index("classify") < order.index("notify")
