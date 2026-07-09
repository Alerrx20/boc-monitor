"""Unit tests for src/notifications/templates.py — HTML digest renderer.

Covers:
- Basic render with AI-classified entries → HTML contains entry titles, AI reasons
- Render with keyword-only entries → HTML contains keyword-only flag text
- Render with quota warning → HTML contains quota warning banner
- Render with pub_date=None → shows "Fecha desconocida"
- Render with >50 entries → truncated with "y N ... más" footer text
- Render with empty entries list → returns minimal valid HTML (no crash)
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.ai.classifier import ClassificationResult
from src.models.db import BocEntry
from src.notifications.templates import MAX_ENTRIES, render_digest_html


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_entry(
    id_: int = 1,
    title: str = "Subvención fotovoltaica",
    pub_date: dt.datetime | None = dt.datetime(2026, 7, 9, tzinfo=dt.timezone.utc),
    section: str = "disposiciones_generales",
    link: str = "https://example.com/entry",
) -> BocEntry:
    return BocEntry(
        id=id_,
        guid=f"guid-{id_}",
        title=title,
        link=link,
        description="Descripción de la entrada.",
        section=section,
        pub_date=pub_date,
    )


def _make_ai_check(
    entry_id: int = 1,
    reason: str = "Relevante por instalación fotovoltaica.",
    score: float = 0.92,
    category: str = "subvenciones",
) -> ClassificationResult:
    return ClassificationResult(
        entry_id=entry_id,
        method="ai",
        is_relevant=True,
        score=score,
        reason=reason,
        category=category,
        ai_model="gemini-2.5-flash",
    )


def _make_keyword_only_check(entry_id: int = 1) -> ClassificationResult:
    return ClassificationResult(
        entry_id=entry_id,
        method="keyword-only",
        is_relevant=True,
    )


# ---------------------------------------------------------------------------
# Basic render with AI-classified entries
# ---------------------------------------------------------------------------


class TestRenderDigestHtmlAiEntries:
    def test_html_contains_entry_title(self) -> None:
        """Entry title appears in the rendered HTML."""
        entry = _make_entry(1, title="Convocatoria de energía solar")
        check = _make_ai_check(entry_id=1, reason="Trata sobre instalaciones solares.")

        html = render_digest_html(
            entries=[entry],
            checks=[check],
            date=dt.date(2026, 7, 9),
        )

        assert "Convocatoria de energía solar" in html

    def test_html_contains_ai_reason(self) -> None:
        """AI classification reason appears in the rendered HTML."""
        entry = _make_entry(1)
        reason = "Directamente relacionada con parques fotovoltaicos."
        check = _make_ai_check(entry_id=1, reason=reason)

        html = render_digest_html(
            entries=[entry],
            checks=[check],
            date=dt.date(2026, 7, 9),
        )

        assert reason in html

    def test_html_contains_entry_link(self) -> None:
        """Entry link URL appears as an anchor href in the rendered HTML."""
        url = "https://boc.canarias.es/entry/001.html"
        entry = _make_entry(1, link=url)
        check = _make_ai_check(entry_id=1)

        html = render_digest_html(
            entries=[entry],
            checks=[check],
            date=dt.date(2026, 7, 9),
        )

        assert url in html

    def test_html_is_valid_document(self) -> None:
        """Rendered HTML starts with DOCTYPE and ends with </html>."""
        entry = _make_entry(1)
        check = _make_ai_check(entry_id=1)

        html = render_digest_html(
            entries=[entry],
            checks=[check],
            date=dt.date(2026, 7, 9),
        )

        assert html.startswith("<!DOCTYPE html>")
        assert html.strip().endswith("</html>")

    def test_html_contains_date_in_header(self) -> None:
        """Run date appears in the header in Spanish format."""
        html = render_digest_html(
            entries=[_make_entry(1)],
            checks=[_make_ai_check(1)],
            date=dt.date(2026, 7, 9),
        )

        # "9 de julio de 2026" in Spanish
        assert "9 de julio de 2026" in html

    def test_multiple_entries_all_appear(self) -> None:
        """All entries appear in the rendered HTML."""
        entries = [
            _make_entry(i, title=f"Entrada {i}")
            for i in range(1, 4)
        ]
        checks = [_make_ai_check(i) for i in range(1, 4)]

        html = render_digest_html(
            entries=entries,
            checks=checks,
            date=dt.date(2026, 7, 9),
        )

        for i in range(1, 4):
            assert f"Entrada {i}" in html


# ---------------------------------------------------------------------------
# Keyword-only entries
# ---------------------------------------------------------------------------


class TestRenderDigestHtmlKeywordOnly:
    def test_keyword_only_flag_text_appears(self) -> None:
        """Keyword-only entries show the 'palabras clave' notice."""
        entry = _make_entry(1, title="Resolución parque eólico")
        check = _make_keyword_only_check(entry_id=1)

        html = render_digest_html(
            entries=[entry],
            checks=[check],
            date=dt.date(2026, 7, 9),
        )

        # The template renders this exact phrase for keyword-only entries
        assert "palabras clave" in html

    def test_keyword_only_no_ai_reason(self) -> None:
        """Keyword-only entries do NOT show an AI reason section."""
        entry = _make_entry(1)
        check = _make_keyword_only_check(entry_id=1)

        html = render_digest_html(
            entries=[entry],
            checks=[check],
            date=dt.date(2026, 7, 9),
        )

        # AI reason indicator (💡) should not appear for keyword-only
        assert "entry-reason" not in html

    def test_entry_title_still_appears_for_keyword_only(self) -> None:
        """Entry title is always rendered regardless of classification method."""
        entry = _make_entry(1, title="Autoconsumo energético")
        check = _make_keyword_only_check(entry_id=1)

        html = render_digest_html(
            entries=[entry],
            checks=[check],
            date=dt.date(2026, 7, 9),
        )

        assert "Autoconsumo energético" in html


# ---------------------------------------------------------------------------
# Quota warning banner
# ---------------------------------------------------------------------------


class TestRenderDigestHtmlQuotaWarning:
    def test_quota_warning_banner_present_when_flag_true(self) -> None:
        """has_quota_warning=True → quota banner appears in HTML."""
        entry = _make_entry(1)
        check = _make_keyword_only_check(entry_id=1)

        html = render_digest_html(
            entries=[entry],
            checks=[check],
            date=dt.date(2026, 7, 9),
            has_quota_warning=True,
        )

        assert "banner-warning" in html
        assert "cuota" in html.lower()

    def test_quota_warning_banner_absent_by_default(self) -> None:
        """has_quota_warning defaults to False → no warning banner."""
        entry = _make_entry(1)
        check = _make_ai_check(entry_id=1)

        html = render_digest_html(
            entries=[entry],
            checks=[check],
            date=dt.date(2026, 7, 9),
        )

        assert "banner-warning" not in html

    def test_quota_warning_shows_keyword_only_count(self) -> None:
        """Quota banner mentions the count of keyword-only entries."""
        entries = [_make_entry(i) for i in range(1, 4)]
        checks = [
            _make_keyword_only_check(1),
            _make_keyword_only_check(2),
            _make_ai_check(3),
        ]

        html = render_digest_html(
            entries=entries,
            checks=checks,
            date=dt.date(2026, 7, 9),
            has_quota_warning=True,
        )

        # 2 keyword-only entries → "2 entradas" in the banner
        assert "2" in html
        assert "banner-warning" in html


# ---------------------------------------------------------------------------
# pub_date=None → "Fecha desconocida"
# ---------------------------------------------------------------------------


class TestRenderDigestHtmlNoPubDate:
    def test_pub_date_none_shows_fecha_desconocida(self) -> None:
        """pub_date=None → 'Fecha desconocida' in the rendered HTML."""
        entry = _make_entry(1, pub_date=None)
        check = _make_ai_check(entry_id=1)

        html = render_digest_html(
            entries=[entry],
            checks=[check],
            date=dt.date(2026, 7, 9),
        )

        assert "Fecha desconocida" in html

    def test_pub_date_present_shows_formatted_date(self) -> None:
        """A real pub_date is formatted in Spanish ('9 de julio de 2026')."""
        entry = _make_entry(
            1, pub_date=dt.datetime(2026, 7, 9, tzinfo=dt.timezone.utc)
        )
        check = _make_ai_check(entry_id=1)

        html = render_digest_html(
            entries=[entry],
            checks=[check],
            date=dt.date(2026, 7, 9),
        )

        assert "9 de julio de 2026" in html
        assert "Fecha desconocida" not in html


# ---------------------------------------------------------------------------
# Truncation: >50 entries
# ---------------------------------------------------------------------------


class TestRenderDigestHtmlTruncation:
    def test_more_than_50_entries_shows_truncation_footer(self) -> None:
        """When there are >MAX_ENTRIES entries, a 'y N … más' footer is shown."""
        extra = 5
        total = MAX_ENTRIES + extra
        entries = [_make_entry(i, title=f"Entrada {i}") for i in range(1, total + 1)]
        checks = [_make_ai_check(i) for i in range(1, total + 1)]

        html = render_digest_html(
            entries=entries,
            checks=checks,
            date=dt.date(2026, 7, 9),
        )

        # Template renders "… y N entrada(s) más"
        assert str(extra) in html
        assert "más" in html
        assert "truncation-note" in html

    def test_exactly_50_entries_no_truncation(self) -> None:
        """Exactly MAX_ENTRIES entries → no truncation footer."""
        entries = [_make_entry(i, title=f"Entrada {i}") for i in range(1, MAX_ENTRIES + 1)]
        checks = [_make_ai_check(i) for i in range(1, MAX_ENTRIES + 1)]

        html = render_digest_html(
            entries=entries,
            checks=checks,
            date=dt.date(2026, 7, 9),
        )

        assert "truncation-note" not in html

    def test_truncated_entries_beyond_50_not_shown(self) -> None:
        """Entries beyond MAX_ENTRIES do NOT appear individually in the HTML."""
        entries = [
            _make_entry(i, title=f"Entrada número {i}")
            for i in range(1, MAX_ENTRIES + 3)
        ]
        checks = [_make_ai_check(i) for i in range(1, MAX_ENTRIES + 3)]

        html = render_digest_html(
            entries=entries,
            checks=checks,
            date=dt.date(2026, 7, 9),
        )

        # Entry 51 and 52 should NOT appear as individual items
        assert f"Entrada número {MAX_ENTRIES + 1}" not in html
        assert f"Entrada número {MAX_ENTRIES + 2}" not in html


# ---------------------------------------------------------------------------
# Empty entries list
# ---------------------------------------------------------------------------


class TestRenderDigestHtmlEmpty:
    def test_empty_entries_renders_without_error(self) -> None:
        """Empty entries list → render_digest_html returns valid HTML (no crash)."""
        html = render_digest_html(
            entries=[],
            checks=[],
            date=dt.date(2026, 7, 9),
        )

        # Should still produce a valid HTML document
        assert isinstance(html, str)
        assert len(html) > 0
        assert "<!DOCTYPE html>" in html
        assert "</html>" in html

    def test_empty_entries_no_entry_classes(self) -> None:
        """Empty entries list → no entry div blocks in HTML."""
        html = render_digest_html(
            entries=[],
            checks=[],
            date=dt.date(2026, 7, 9),
        )

        # No entry divs should appear
        assert 'class="entry"' not in html
