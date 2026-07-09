"""Unit tests for src/feeds/fetcher.py — async parallel HTTP fetcher.

Uses ``respx`` to mock ``httpx`` requests so no real network I/O occurs.

Covers:
- Successful fetch of multiple feeds → all FeedResponse.ok == True
- Partial failure: one feed returns 404 → that feed ok=False, others ok=True
- Server error: one feed returns 500 → logs error, result has ok=False
- Timeout: one feed times out → logs warning, result has ok=False, status_code=0
- All feeds fail → returns list with all ok=False (does NOT raise)
"""

from __future__ import annotations

import httpx
import pytest
import respx

from src.config import Settings
from src.feeds.fetcher import FeedResponse, fetch_feeds

# ---------------------------------------------------------------------------
# Minimal RSS XML used as mock response bodies
# ---------------------------------------------------------------------------

_RSS_BODY = b"""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>BOC Feed</title>
    <item><title>Test entry</title></item>
  </channel>
</rss>
"""


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def two_section_settings(mock_settings: Settings) -> Settings:
    """Settings with only 2 feed sections to keep tests concise."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=mock_settings.database_url,
        gemini_api_key=mock_settings.gemini_api_key,
        resend_api_key=mock_settings.resend_api_key,
        boc_to_email=mock_settings.boc_to_email,
        boc_from_email=mock_settings.boc_from_email,
        boc_feeds="section_a,section_b",
        boc_base_url="https://feeds.example.com/{section}.rss",
        http_timeout=5,
        keywords=mock_settings.keywords,
        log_level="DEBUG",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _url(section: str) -> str:
    """Return the URL that two_section_settings would produce for *section*."""
    return f"https://feeds.example.com/{section}.rss"


# ---------------------------------------------------------------------------
# Successful fetch of multiple feeds
# ---------------------------------------------------------------------------


class TestFetchFeedsSuccess:
    @respx.mock
    async def test_all_feeds_succeed_returns_ok_responses(
        self, two_section_settings: Settings
    ) -> None:
        """All feeds return 200 → all FeedResponse objects have ok=True."""
        respx.get(_url("section_a")).respond(200, content=_RSS_BODY)
        respx.get(_url("section_b")).respond(200, content=_RSS_BODY)

        responses = await fetch_feeds(two_section_settings)

        assert len(responses) == 2
        assert all(r.ok for r in responses)
        assert all(r.content == _RSS_BODY for r in responses)
        assert all(r.status_code == 200 for r in responses)
        assert all(r.error is None for r in responses)

    @respx.mock
    async def test_responses_ordered_by_section(
        self, two_section_settings: Settings
    ) -> None:
        """Responses are returned in the same order as boc_feed_sections."""
        respx.get(_url("section_a")).respond(200, content=b"<rss-a/>")
        respx.get(_url("section_b")).respond(200, content=b"<rss-b/>")

        responses = await fetch_feeds(two_section_settings)

        assert responses[0].section == "section_a"
        assert responses[0].content == b"<rss-a/>"
        assert responses[1].section == "section_b"
        assert responses[1].content == b"<rss-b/>"


# ---------------------------------------------------------------------------
# Partial failure: one feed returns 404
# ---------------------------------------------------------------------------


class TestFetchFeedsPartialFailure:
    @respx.mock
    async def test_one_feed_404_others_succeed(
        self, two_section_settings: Settings
    ) -> None:
        """One feed returns 404 → that feed ok=False; successful feed ok=True."""
        respx.get(_url("section_a")).respond(200, content=_RSS_BODY)
        respx.get(_url("section_b")).respond(404)

        responses = await fetch_feeds(two_section_settings)

        assert len(responses) == 2

        ok_responses = [r for r in responses if r.ok]
        failed_responses = [r for r in responses if not r.ok]

        assert len(ok_responses) == 1
        assert len(failed_responses) == 1

        failed = next(r for r in responses if r.section == "section_b")
        assert not failed.ok
        assert failed.status_code == 404
        assert failed.error is not None
        assert "404" in failed.error

        succeeded = next(r for r in responses if r.section == "section_a")
        assert succeeded.ok
        assert succeeded.content == _RSS_BODY

    @respx.mock
    async def test_partial_failure_does_not_raise(
        self, two_section_settings: Settings
    ) -> None:
        """fetch_feeds never raises even when some feeds fail."""
        respx.get(_url("section_a")).respond(200, content=_RSS_BODY)
        respx.get(_url("section_b")).respond(503)

        # Should NOT raise — partial results are returned
        responses = await fetch_feeds(two_section_settings)
        assert len(responses) == 2


# ---------------------------------------------------------------------------
# Server error: one feed returns 500
# ---------------------------------------------------------------------------


class TestFetchFeedsServerError:
    @respx.mock
    async def test_500_response_logged_continues(
        self, two_section_settings: Settings
    ) -> None:
        """A 500 response → ok=False, error field set, no exception raised."""
        respx.get(_url("section_a")).respond(500, content=b"Internal Server Error")
        respx.get(_url("section_b")).respond(200, content=_RSS_BODY)

        responses = await fetch_feeds(two_section_settings)

        assert len(responses) == 2

        failed = next(r for r in responses if r.section == "section_a")
        assert not failed.ok
        assert failed.status_code == 500
        assert failed.content is None
        assert failed.error is not None

        succeeded = next(r for r in responses if r.section == "section_b")
        assert succeeded.ok


# ---------------------------------------------------------------------------
# Timeout: one feed times out
# ---------------------------------------------------------------------------


class TestFetchFeedsTimeout:
    @respx.mock
    async def test_timeout_returns_empty_for_that_feed(
        self, two_section_settings: Settings
    ) -> None:
        """A timeout → ok=False, status_code=0, error contains 'timeout'."""
        respx.get(_url("section_a")).mock(
            side_effect=httpx.TimeoutException("connect timeout")
        )
        respx.get(_url("section_b")).respond(200, content=_RSS_BODY)

        responses = await fetch_feeds(two_section_settings)

        assert len(responses) == 2

        timed_out = next(r for r in responses if r.section == "section_a")
        assert not timed_out.ok
        assert timed_out.status_code == 0
        assert timed_out.content is None
        assert timed_out.error is not None
        assert "timeout" in timed_out.error

        succeeded = next(r for r in responses if r.section == "section_b")
        assert succeeded.ok

    @respx.mock
    async def test_timeout_does_not_raise(
        self, two_section_settings: Settings
    ) -> None:
        """fetch_feeds never propagates TimeoutException — wraps it in FeedResponse."""
        respx.get(_url("section_a")).mock(
            side_effect=httpx.TimeoutException("read timeout")
        )
        respx.get(_url("section_b")).mock(
            side_effect=httpx.TimeoutException("read timeout")
        )

        # Must not raise
        responses = await fetch_feeds(two_section_settings)
        assert len(responses) == 2
        assert all(not r.ok for r in responses)


# ---------------------------------------------------------------------------
# All feeds fail
# ---------------------------------------------------------------------------


class TestFetchFeedsAllFail:
    @respx.mock
    async def test_all_feeds_fail_returns_empty_list_of_failures(
        self, two_section_settings: Settings
    ) -> None:
        """All feeds fail → returns list with all ok=False, does NOT raise."""
        respx.get(_url("section_a")).respond(500)
        respx.get(_url("section_b")).respond(404)

        responses = await fetch_feeds(two_section_settings)

        assert len(responses) == 2
        assert all(not r.ok for r in responses)
        # Pipeline can detect this and abort — but fetch_feeds itself does not raise
        assert all(isinstance(r, FeedResponse) for r in responses)

    @respx.mock
    async def test_all_feeds_network_error_does_not_raise(
        self, two_section_settings: Settings
    ) -> None:
        """Network-level errors (ConnectError) are captured, not propagated."""
        respx.get(_url("section_a")).mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        respx.get(_url("section_b")).mock(
            side_effect=httpx.ConnectError("connection refused")
        )

        responses = await fetch_feeds(two_section_settings)

        assert len(responses) == 2
        assert all(not r.ok for r in responses)
        assert all(r.status_code == 0 for r in responses)
        assert all(r.error is not None for r in responses)
