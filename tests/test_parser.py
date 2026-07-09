"""Tests for src/feeds/parser.py — RSS parsing and GUID deduplication.

Covers:
- Well-formed entry → correct BocEntry fields
- Missing/empty guid → entry skipped (warning logged)
- Malformed pubDate → pub_date=None (not an error)
- HTML stripped from description
- dedup_and_persist: new GUIDs inserted, existing GUIDs skipped
- Failed feed response (ok=False) → skipped by parse_entries
"""

from __future__ import annotations

import datetime as dt
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.feeds.fetcher import FeedResponse
from src.feeds.parser import dedup_and_persist, parse_entries
from src.models.db import BocEntry


# ---------------------------------------------------------------------------
# parse_entries tests
# ---------------------------------------------------------------------------


class TestParseEntries:
    def _make_response(
        self,
        section: str = "disposiciones_generales",
        content: bytes | None = None,
        ok: bool = True,
    ) -> FeedResponse:
        if content is None and ok:
            content = b""
        return FeedResponse(
            section=section,
            url=f"https://example.com/{section}.rss",
            content=content,
            status_code=200 if ok else 404,
            error=None if ok else "http_error: 404",
        )

    def test_well_formed_entry_produces_correct_boc_entry(
        self, sample_feed_xml: bytes
    ) -> None:
        """A complete, well-formed RSS item maps to a BocEntry with all fields."""
        response = FeedResponse(
            section="disposiciones_generales",
            url="https://example.com/feed.rss",
            content=sample_feed_xml,
            status_code=200,
        )
        entries = parse_entries([response])

        # sample_feed.xml has 4 valid entries (1 has missing guid → skipped)
        assert len(entries) == 4

        first = entries[0]
        assert first.title == "Orden de 1 de julio de 2026, de subvención para instalaciones fotovoltaicas"
        assert first.link == "https://www.gobiernodecanarias.org/boc/2026/131/001.html"
        assert first.guid == "https://www.gobiernodecanarias.org/boc/2026/131/001.html"
        assert first.section == "disposiciones_generales"
        # HTML should be stripped from description
        assert "<p>" not in first.description
        assert "<strong>" not in first.description
        assert "fotovoltaicos" in first.description

    def test_html_stripped_from_description(self, sample_feed_xml: bytes) -> None:
        """Description HTML tags are stripped; plain text is preserved."""
        response = FeedResponse(
            section="disposiciones_generales",
            url="https://example.com/feed.rss",
            content=sample_feed_xml,
            status_code=200,
        )
        entries = parse_entries([response])

        first = entries[0]
        assert "<" not in first.description
        assert "subvenciones" in first.description

    def test_missing_guid_entry_is_skipped(
        self, sample_feed_xml: bytes, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Entry 4 in sample_feed.xml has an empty guid and must be skipped."""
        import logging

        response = FeedResponse(
            section="disposiciones_generales",
            url="https://example.com/feed.rss",
            content=sample_feed_xml,
            status_code=200,
        )
        with caplog.at_level(logging.WARNING):
            entries = parse_entries([response])

        # 5 items in fixture, 1 with empty guid → 4 entries
        assert len(entries) == 4
        guids = {e.guid for e in entries}
        assert "" not in guids
        # Warning should have been logged
        assert any("guid" in r.message.lower() for r in caplog.records)

    def test_malformed_pub_date_sets_none(self, sample_feed_xml: bytes) -> None:
        """Entry with 'NOT A VALID DATE AT ALL' pubDate gets pub_date=None."""
        response = FeedResponse(
            section="disposiciones_generales",
            url="https://example.com/feed.rss",
            content=sample_feed_xml,
            status_code=200,
        )
        entries = parse_entries([response])

        # Entry 3 (index 2 after skipping nothing yet — guid-missing is entry 4)
        # Find the entry about "La Palma"
        palma_entry = next(
            (e for e in entries if "La Palma" in e.title), None
        )
        assert palma_entry is not None
        assert palma_entry.pub_date is None

    def test_valid_pub_date_is_parsed(self, sample_feed_xml: bytes) -> None:
        """Entries with valid RFC 2822 pubDate get a timezone-aware datetime."""
        response = FeedResponse(
            section="disposiciones_generales",
            url="https://example.com/feed.rss",
            content=sample_feed_xml,
            status_code=200,
        )
        entries = parse_entries([response])

        dated = [e for e in entries if e.pub_date is not None]
        assert len(dated) >= 1
        for entry in dated:
            assert entry.pub_date.tzinfo is not None

    def test_failed_feed_response_is_skipped(self) -> None:
        """A FeedResponse with ok=False produces no entries."""
        failed_response = FeedResponse(
            section="anuncios",
            url="https://example.com/anuncios.rss",
            content=None,
            status_code=404,
            error="http_error: 404",
        )
        entries = parse_entries([failed_response])
        assert entries == []

    def test_multiple_sections_aggregated(self, sample_feed_xml: bytes) -> None:
        """Entries from multiple successful feed responses are combined."""
        r1 = FeedResponse(
            section="disposiciones_generales",
            url="https://example.com/dg.rss",
            content=sample_feed_xml,
            status_code=200,
        )
        r2 = FeedResponse(
            section="otras_resoluciones",
            url="https://example.com/or.rss",
            content=sample_feed_xml,
            status_code=200,
        )
        entries = parse_entries([r1, r2])
        # Each fixture has 4 valid entries; 2 sections → 8 total
        assert len(entries) == 8

    def test_inline_rss_minimal(self, sample_rss_xml: bytes) -> None:
        """Inline minimal RSS fixture produces two entries."""
        response = FeedResponse(
            section="disposiciones_generales",
            url="https://example.com/feed.rss",
            content=sample_rss_xml,
            status_code=200,
        )
        entries = parse_entries([response])
        assert len(entries) == 2
        assert entries[0].title == "Orden de subvención fotovoltaica"
        assert entries[1].title == "Nombramiento de personal administrativo"


# ---------------------------------------------------------------------------
# dedup_and_persist tests
# ---------------------------------------------------------------------------


class TestDedupAndPersist:
    def _make_entry(self, guid: str, title: str = "Test") -> BocEntry:
        return BocEntry(
            guid=guid,
            title=title,
            link=f"https://example.com/{guid}",
            description="",
            section="disposiciones_generales",
        )

    async def test_new_entries_are_inserted(self, mock_session: AsyncMock) -> None:
        """New GUIDs not in the DB are inserted and returned."""
        entry = self._make_entry("guid-001")

        # Mock execute to return empty result (no existing GUIDs)
        mock_result = MagicMock()
        mock_result.__iter__ = lambda self: iter([])
        mock_session.execute.return_value = mock_result

        result = await dedup_and_persist([entry], mock_session)

        assert len(result) == 1
        assert result[0].guid == "guid-001"
        mock_session.add_all.assert_called_once()
        mock_session.flush.assert_called_once()

    async def test_existing_guid_is_skipped(self, mock_session: AsyncMock) -> None:
        """A GUID already in the DB is not re-inserted."""
        entry = self._make_entry("guid-already-exists")

        # Mock execute to return the existing GUID
        mock_result = MagicMock()
        mock_result.__iter__ = lambda self: iter([("guid-already-exists",)])
        mock_session.execute.return_value = mock_result

        result = await dedup_and_persist([entry], mock_session)

        assert result == []
        mock_session.add_all.assert_not_called()

    async def test_empty_input_returns_empty(self, mock_session: AsyncMock) -> None:
        """Empty input list returns empty list without DB query."""
        result = await dedup_and_persist([], mock_session)
        assert result == []
        mock_session.execute.assert_not_called()

    async def test_mixed_new_and_existing(self, mock_session: AsyncMock) -> None:
        """Only new GUIDs are returned; existing ones are filtered out."""
        new_entry = self._make_entry("guid-new")
        old_entry = self._make_entry("guid-old")

        mock_result = MagicMock()
        mock_result.__iter__ = lambda self: iter([("guid-old",)])
        mock_session.execute.return_value = mock_result

        result = await dedup_and_persist([new_entry, old_entry], mock_session)

        assert len(result) == 1
        assert result[0].guid == "guid-new"

    async def test_batch_dedup_prevents_within_batch_duplicates(
        self, mock_session: AsyncMock
    ) -> None:
        """Two entries with the same GUID in the same batch — only one inserted."""
        e1 = self._make_entry("guid-dup")
        e2 = self._make_entry("guid-dup")  # same guid

        mock_result = MagicMock()
        mock_result.__iter__ = lambda self: iter([])
        mock_session.execute.return_value = mock_result

        result = await dedup_and_persist([e1, e2], mock_session)

        # Only one should be inserted
        assert len(result) == 1
        assert result[0].guid == "guid-dup"
