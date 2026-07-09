"""Async Resend email integration for the daily BOC digest.

Responsibilities
----------------
1. Idempotency check — query ``Notification`` table for today's sent record.
2. Skip send when zero relevant entries were found.
3. Render HTML via ``templates.render_digest_html``.
4. Send via the Resend Python SDK with exponential backoff on 429.
5. Insert one ``Notification`` audit record regardless of outcome.

Error handling
--------------
- Resend 429 (rate limit): retry up to 3 times (1s, 2s, 4s backoff); if all
  fail, record ``status="failed"`` and return — pipeline continues (exit 0).
- Resend 4xx daily limit / other 4xx: record ``status="failed"``; pipeline
  continues (exit 0).
- Resend 401/403 (invalid key): record ``status="failed"``, log CRITICAL,
  then raise so the pipeline exits 1 (unrecoverable config error).
- Missing ``BOC_TO_EMAIL`` config: record ``status="failed"``, log CRITICAL,
  then raise (exit 1).
- ``Notification`` insert failure: propagates to the pipeline boundary for
  the orchestrator to handle.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.ai.classifier import ClassificationResult
from src.config import Settings
from src.models.db import BocEntry, Notification
from src.notifications.templates import render_digest_html

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Backoff delays (seconds) for Resend 429 retries
_RESEND_BACKOFF: tuple[float, ...] = (1.0, 2.0, 4.0)


class ResendAuthError(Exception):
    """Raised when Resend returns HTTP 401/403 — unrecoverable config error."""


async def send_digest(
    entries: list[BocEntry],
    checks: list[ClassificationResult],
    settings: Settings,
    session: AsyncSession,
) -> Notification:
    """Build and send (or skip) the daily BOC digest email.

    This is the single public interface for Phase 4.  It handles all error
    paths internally and always returns a ``Notification`` record — even when
    sending is skipped or fails.

    Parameters
    ----------
    entries:
        Relevant ``BocEntry`` objects (``is_relevant=True`` checks already
        filtered upstream).  Pass an empty list to trigger the skip path.
    checks:
        Classification results corresponding to *entries*.
    settings:
        Application settings with Resend credentials and email addresses.
    session:
        Active async SQLAlchemy session.  The caller commits.

    Returns
    -------
    Notification
        The newly created (or found) ``Notification`` record.

    Raises
    ------
    ResendAuthError
        When Resend returns 401/403, indicating an invalid API key.
        The pipeline should exit with code 1.
    """
    today = date.today()

    # ── Idempotency check ─────────────────────────────────────────────────────
    existing = await _find_existing_notification(session, today)
    if existing is not None:
        logger.info(
            "Digest already sent today — skipping",
            extra={"digest_date": today.isoformat(), "status": existing.status},
        )
        return existing

    # ── Skip when no relevant entries ─────────────────────────────────────────
    if not entries:
        logger.info("No relevant entries — digest skipped")
        notification = Notification(
            digest_date=today,
            entry_count=0,
            status="skipped",
        )
        session.add(notification)
        await session.flush()
        return notification

    # ── Render HTML ───────────────────────────────────────────────────────────
    has_quota_warning = any(c.method == "keyword-only" for c in checks)
    html_body = render_digest_html(
        entries=entries,
        checks=checks,
        date=today,
        has_quota_warning=has_quota_warning,
    )

    subject = f"[BOC Monitor] Resumen {today.strftime('%d/%m/%Y')}"

    # ── Validate config before attempting send ────────────────────────────────
    if not settings.boc_to_email:
        msg = "BOC_TO_EMAIL is not configured — cannot send digest"
        logger.critical(msg)
        notification = Notification(
            digest_date=today,
            entry_count=len(entries),
            status="failed",
            error_message=msg,
        )
        session.add(notification)
        await session.flush()
        raise ResendAuthError(msg)

    # ── Send via Resend SDK ───────────────────────────────────────────────────
    resend_id, error_msg, should_raise = await _send_with_retry(
        settings=settings,
        subject=subject,
        html_body=html_body,
        entry_count=len(entries),
    )

    if resend_id:
        # Success
        notification = Notification(
            digest_date=today,
            entry_count=len(entries),
            status="sent",
            sent_at=datetime.now(tz=timezone.utc),
            resend_id=resend_id,
        )
        session.add(notification)
        await session.flush()
        logger.info(
            "Digest email sent",
            extra={
                "resend_id": resend_id,
                "entry_count": len(entries),
                "digest_date": today.isoformat(),
            },
        )
    else:
        # Send failed
        notification = Notification(
            digest_date=today,
            entry_count=len(entries),
            status="failed",
            error_message=error_msg,
        )
        session.add(notification)
        await session.flush()

        if should_raise:
            raise ResendAuthError(error_msg or "Resend auth error")

    return notification


async def _find_existing_notification(
    session: AsyncSession,
    today: date,
) -> Notification | None:
    """Query the ``notifications`` table for a sent record for *today*.

    Parameters
    ----------
    session:
        Active async SQLAlchemy session.
    today:
        The calendar date to check.

    Returns
    -------
    Notification | None
        The existing record if found with ``status="sent"``, else ``None``.
    """
    result = await session.execute(
        select(Notification).where(
            Notification.digest_date == today,
            Notification.status == "sent",
        )
    )
    return result.scalar_one_or_none()


async def _send_with_retry(
    settings: Settings,
    subject: str,
    html_body: str,
    entry_count: int,
) -> tuple[str | None, str | None, bool]:
    """Attempt to send the email via Resend SDK with 429 backoff.

    Parameters
    ----------
    settings:
        Resend credentials and sender/recipient config.
    subject:
        Email subject line.
    html_body:
        Rendered HTML body.
    entry_count:
        Number of entries in the digest (for logging).

    Returns
    -------
    tuple[str | None, str | None, bool]
        ``(resend_message_id, error_message, should_raise_auth_error)``.
        On success: ``(id, None, False)``.
        On failure: ``(None, error_str, True_if_auth_error)``.
    """
    last_error: str | None = None

    for attempt, delay in enumerate(_RESEND_BACKOFF, start=1):
        try:
            resend_id = await _call_resend(settings, subject, html_body)
            return resend_id, None, False

        except _ResendRateLimitError as exc:
            last_error = str(exc)
            logger.warning(
                "Resend rate limit — retrying",
                extra={"attempt": attempt, "delay": delay, "error": last_error},
            )
            if attempt < len(_RESEND_BACKOFF):
                await asyncio.sleep(delay)

        except _ResendAuthenticationError as exc:
            last_error = str(exc)
            logger.critical(
                "Resend authentication error — invalid API key",
                extra={"error": last_error},
            )
            return None, last_error, True  # should_raise=True → exit 1

        except _ResendDailyLimitError as exc:
            last_error = str(exc)
            logger.warning(
                "Resend daily limit reached — digest not sent",
                extra={"error": last_error},
            )
            return None, last_error, False  # recoverable — exit 0

        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            logger.error(
                "Resend send failed (unexpected error)",
                extra={"attempt": attempt, "error": last_error},
            )
            if attempt < len(_RESEND_BACKOFF):
                await asyncio.sleep(delay)

    # All retries exhausted
    logger.error(
        "Resend send failed after all retries — recording as failed",
        extra={"error": last_error},
    )
    return None, last_error, False


async def _call_resend(
    settings: Settings,
    subject: str,
    html_body: str,
) -> str:
    """Send the email using the Resend SDK (blocking call in executor).

    Parameters
    ----------
    settings:
        Resend credentials and addresses.
    subject:
        Email subject line.
    html_body:
        Rendered HTML body.

    Returns
    -------
    str
        Resend message ID on success.

    Raises
    ------
    _ResendRateLimitError
        On HTTP 429.
    _ResendAuthenticationError
        On HTTP 401 or 403.
    _ResendDailyLimitError
        On daily send-limit exhaustion (Resend-specific 4xx code).
    Exception
        Any other SDK or network error.
    """

    def _sync_send() -> str:
        try:
            import resend  # type: ignore[import-untyped]

            resend.api_key = settings.resend_api_key

            params: resend.Emails.SendParams = {
                "from": settings.boc_from_email,
                "to": [settings.boc_to_email],
                "subject": subject,
                "html": html_body,
            }
            result = resend.Emails.send(params)
            return result["id"]

        except Exception as exc:
            exc_str = str(exc).lower()

            # Map to specific internal error types based on status code / message
            if "401" in exc_str or "403" in exc_str or "unauthorized" in exc_str or "forbidden" in exc_str:
                raise _ResendAuthenticationError(str(exc)) from exc
            if "429" in exc_str or "rate limit" in exc_str or "rate_limit" in exc_str:
                raise _ResendRateLimitError(str(exc)) from exc
            if "daily" in exc_str and ("limit" in exc_str or "quota" in exc_str):
                raise _ResendDailyLimitError(str(exc)) from exc
            raise

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _sync_send)


# ---------------------------------------------------------------------------
# Internal exception types for Resend error classification
# ---------------------------------------------------------------------------


class _ResendRateLimitError(Exception):
    """HTTP 429 — retry with backoff."""


class _ResendAuthenticationError(Exception):
    """HTTP 401/403 — invalid API key; unrecoverable."""


class _ResendDailyLimitError(Exception):
    """Resend free-tier daily send limit reached; recoverable (exit 0)."""
