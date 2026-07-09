"""Async parallel HTTP fetcher for BOC RSS feeds.

Fetches all configured feed sections concurrently using ``httpx.AsyncClient``.
Per-feed failures (HTTP errors, timeouts) are captured and logged without
aborting the pipeline — partial results are returned for downstream processing.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

import httpx

from src.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class FeedResponse:
    """Result of a single RSS feed fetch attempt.

    Attributes
    ----------
    section:
        Feed section name (e.g. ``"disposiciones_generales"``).
    url:
        The URL that was fetched.
    content:
        Raw RSS XML bytes on success, ``None`` on failure.
    status_code:
        HTTP status code (0 on network-level error / timeout).
    error:
        Human-readable error description on failure, ``None`` on success.
    """

    section: str
    url: str
    content: bytes | None
    status_code: int
    error: str | None = field(default=None)

    @property
    def ok(self) -> bool:
        """Return ``True`` when the fetch succeeded and content is available."""
        return self.content is not None and self.error is None


async def _fetch_one(
    client: httpx.AsyncClient,
    section: str,
    url: str,
    timeout: int,
) -> FeedResponse:
    """Fetch a single RSS feed URL.

    Parameters
    ----------
    client:
        Shared ``httpx.AsyncClient`` instance.
    section:
        Section name used for logging and the returned ``FeedResponse``.
    url:
        Full RSS feed URL.
    timeout:
        HTTP request timeout in seconds.

    Returns
    -------
    FeedResponse
        Always returns a ``FeedResponse`` — never raises.  Errors are
        captured in ``FeedResponse.error`` and logged.
    """
    try:
        response = await client.get(url, timeout=timeout)
        response.raise_for_status()
        logger.info(
            "Feed fetched",
            extra={
                "section": section,
                "url": url,
                "status_code": response.status_code,
                "bytes": len(response.content),
            },
        )
        return FeedResponse(
            section=section,
            url=url,
            content=response.content,
            status_code=response.status_code,
        )

    except httpx.TimeoutException as exc:
        logger.warning(
            "Feed fetch timed out",
            extra={"section": section, "url": url, "error": str(exc)},
        )
        return FeedResponse(
            section=section,
            url=url,
            content=None,
            status_code=0,
            error=f"timeout: {exc}",
        )

    except httpx.HTTPStatusError as exc:
        logger.error(
            "Feed fetch HTTP error",
            extra={
                "section": section,
                "url": url,
                "status_code": exc.response.status_code,
                "error": str(exc),
            },
        )
        return FeedResponse(
            section=section,
            url=url,
            content=None,
            status_code=exc.response.status_code,
            error=f"http_error: {exc.response.status_code}",
        )

    except httpx.RequestError as exc:
        logger.error(
            "Feed fetch network error",
            extra={"section": section, "url": url, "error": str(exc)},
        )
        return FeedResponse(
            section=section,
            url=url,
            content=None,
            status_code=0,
            error=f"network_error: {exc}",
        )


async def fetch_feeds(settings: Settings) -> list[FeedResponse]:
    """Fetch all configured BOC RSS feeds in parallel.

    Uses ``asyncio.gather`` so all 4 feeds are fetched concurrently.
    A failure on any single feed does not affect the others — the pipeline
    receives partial results and continues.

    Parameters
    ----------
    settings:
        Application settings supplying ``boc_feed_sections``,
        ``boc_base_url``, and ``http_timeout``.

    Returns
    -------
    list[FeedResponse]
        One ``FeedResponse`` per configured section, in the order they appear
        in ``settings.boc_feed_sections``.  Failed fetches have ``ok=False``.
    """
    sections = settings.boc_feed_sections
    timeout = settings.http_timeout

    logger.info(
        "Starting parallel feed fetch",
        extra={"sections": sections, "timeout": timeout},
    )

    async with httpx.AsyncClient(
        headers={"User-Agent": "BOC-Monitor/1.0 (github.com/boc-monitor)"},
        follow_redirects=True,
    ) as client:
        tasks = [
            _fetch_one(client, section, settings.feed_url(section), timeout)
            for section in sections
        ]
        responses: list[FeedResponse] = await asyncio.gather(*tasks)

    successful = sum(1 for r in responses if r.ok)
    failed = len(responses) - successful

    logger.info(
        "Feed fetch complete",
        extra={
            "total": len(responses),
            "successful": successful,
            "failed": failed,
        },
    )

    return responses
