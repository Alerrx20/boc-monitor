"""Tests for src/notifications/email.py — Resend digest email sender.

Mocks the ``resend`` SDK — no real HTTP calls.

Covers:
- First send → Notification(status="sent")
- Duplicate run same day → skip (status="sent" already exists)
- No relevant entries → Notification(status="skipped")
- Resend 429 retry → eventual success
- Resend 429 exhausted → Notification(status="failed"), exit 0 (no raise)
- Resend 401 → ResendAuthError raised (exit 1)
- Missing BOC_TO_EMAIL → ResendAuthError raised (exit 1)
"""

from __future__ import annotations

import datetime as dt
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.ai.classifier import ClassificationResult
from src.config import Settings
from src.models.db import BocEntry, Notification
from src.notifications.email import ResendAuthError, send_digest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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


def _make_check(entry_id: int = 1) -> ClassificationResult:
    return ClassificationResult(
        entry_id=entry_id,
        method="ai",
        is_relevant=True,
        score=0.92,
        reason="Relevante.",
        category="subvenciones",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSendDigest:
    @patch("src.notifications.email.date")
    async def test_first_send_returns_sent_notification(
        self,
        mock_date: MagicMock,
        mock_settings: Settings,
        mock_session: AsyncMock,
    ) -> None:
        """Successful first send → Notification with status='sent'."""
        today = dt.date(2026, 7, 8)
        mock_date.today.return_value = today

        # No existing notification
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        entries = [_make_entry(1)]
        checks = [_make_check(1)]

        with patch("src.notifications.email._call_resend", new_callable=AsyncMock) as mock_resend:
            mock_resend.return_value = "resend-msg-id-001"
            notification = await send_digest(entries, checks, mock_settings, mock_session)

        assert notification.status == "sent"
        assert notification.resend_id == "resend-msg-id-001"
        assert notification.entry_count == 1
        assert notification.digest_date == today
        mock_session.add.assert_called_once()
        mock_session.flush.assert_called_once()

    @patch("src.notifications.email.date")
    async def test_duplicate_run_same_day_skips(
        self,
        mock_date: MagicMock,
        mock_settings: Settings,
        mock_session: AsyncMock,
        sent_notification: Notification,
    ) -> None:
        """Existing 'sent' notification → send_digest returns it immediately."""
        today = dt.date(2026, 7, 8)
        mock_date.today.return_value = today
        sent_notification.digest_date = today

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = sent_notification
        mock_session.execute.return_value = mock_result

        entries = [_make_entry(1)]
        checks = [_make_check(1)]

        with patch("src.notifications.email._call_resend", new_callable=AsyncMock) as mock_resend:
            notification = await send_digest(entries, checks, mock_settings, mock_session)

        # Resend should NOT be called
        mock_resend.assert_not_called()
        assert notification.status == "sent"

    @patch("src.notifications.email.date")
    async def test_no_entries_records_skipped(
        self,
        mock_date: MagicMock,
        mock_settings: Settings,
        mock_session: AsyncMock,
    ) -> None:
        """Empty entries list → Notification(status='skipped', entry_count=0)."""
        today = dt.date(2026, 7, 8)
        mock_date.today.return_value = today

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        with patch("src.notifications.email._call_resend", new_callable=AsyncMock) as mock_resend:
            notification = await send_digest([], [], mock_settings, mock_session)

        mock_resend.assert_not_called()
        assert notification.status == "skipped"
        assert notification.entry_count == 0

    @patch("src.notifications.email.date")
    @patch("src.notifications.email.asyncio.sleep", new_callable=AsyncMock)
    async def test_resend_429_retry_succeeds(
        self,
        mock_sleep: AsyncMock,
        mock_date: MagicMock,
        mock_settings: Settings,
        mock_session: AsyncMock,
    ) -> None:
        """429 on first attempt → retry → success on second attempt."""
        today = dt.date(2026, 7, 8)
        mock_date.today.return_value = today

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        entries = [_make_entry(1)]
        checks = [_make_check(1)]

        call_count = 0

        async def fake_call_resend(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                from src.notifications.email import _ResendRateLimitError
                raise _ResendRateLimitError("429 rate limit")
            return "resend-retry-success"

        with patch("src.notifications.email._call_resend", side_effect=fake_call_resend):
            notification = await send_digest(entries, checks, mock_settings, mock_session)

        assert notification.status == "sent"
        assert notification.resend_id == "resend-retry-success"
        assert call_count == 2
        mock_sleep.assert_called_once()

    @patch("src.notifications.email.date")
    @patch("src.notifications.email.asyncio.sleep", new_callable=AsyncMock)
    async def test_resend_429_all_retries_exhausted_returns_failed(
        self,
        mock_sleep: AsyncMock,
        mock_date: MagicMock,
        mock_settings: Settings,
        mock_session: AsyncMock,
    ) -> None:
        """All 429 retries exhausted → status='failed', no raise (exit 0)."""
        today = dt.date(2026, 7, 8)
        mock_date.today.return_value = today

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        entries = [_make_entry(1)]
        checks = [_make_check(1)]

        async def always_429(*args, **kwargs):
            from src.notifications.email import _ResendRateLimitError
            raise _ResendRateLimitError("429 persistent")

        with patch("src.notifications.email._call_resend", side_effect=always_429):
            notification = await send_digest(entries, checks, mock_settings, mock_session)

        assert notification.status == "failed"
        assert notification.entry_count == 1
        # Should NOT raise — pipeline exits 0 on Resend failure

    @patch("src.notifications.email.date")
    async def test_resend_401_raises_auth_error(
        self,
        mock_date: MagicMock,
        mock_settings: Settings,
        mock_session: AsyncMock,
    ) -> None:
        """Resend 401 → ResendAuthError raised (pipeline should exit 1)."""
        today = dt.date(2026, 7, 8)
        mock_date.today.return_value = today

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        entries = [_make_entry(1)]
        checks = [_make_check(1)]

        async def raise_auth_error(*args, **kwargs):
            from src.notifications.email import _ResendAuthenticationError
            raise _ResendAuthenticationError("401 Unauthorized")

        with patch("src.notifications.email._call_resend", side_effect=raise_auth_error):
            with pytest.raises(ResendAuthError):
                await send_digest(entries, checks, mock_settings, mock_session)

        # Notification with status='failed' should still be persisted
        mock_session.add.assert_called()
        added_notification = mock_session.add.call_args[0][0]
        assert isinstance(added_notification, Notification)
        assert added_notification.status == "failed"

    @patch("src.notifications.email.date")
    async def test_missing_boc_to_email_raises_auth_error(
        self,
        mock_date: MagicMock,
        mock_session: AsyncMock,
    ) -> None:
        """Missing BOC_TO_EMAIL config → ResendAuthError raised (exit 1)."""
        today = dt.date(2026, 7, 8)
        mock_date.today.return_value = today

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        # Settings with empty boc_to_email
        settings_no_email = Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://test:test@localhost/test",
            gemini_api_key="key",
            resend_api_key="resend-key",
            boc_to_email="",  # missing
            boc_from_email="boc@resend.dev",
        )

        entries = [_make_entry(1)]
        checks = [_make_check(1)]

        with patch("src.notifications.email._call_resend", new_callable=AsyncMock):
            with pytest.raises(ResendAuthError):
                await send_digest(entries, checks, settings_no_email, mock_session)
