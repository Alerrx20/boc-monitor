"""Tests for src/filters/keywords.py — keyword pre-filter.

Covers:
- Case-insensitive keyword match against title
- Case-insensitive keyword match against description
- No match → entry rejected
- Empty keyword list → all entries pass (misconfig path)
- Large volume (794 entries < 5s budget)
- Parametrized: match / no-match / partial match
"""

from __future__ import annotations

import time

import pytest

from src.filters.keywords import KeywordFilter
from src.models.db import BocEntry


def _make_entry(
    title: str = "",
    description: str = "",
    guid: str = "test-guid",
) -> BocEntry:
    """Build a minimal ``BocEntry`` for filter testing."""
    return BocEntry(
        id=1,
        guid=guid,
        title=title,
        link="https://example.com",
        description=description,
        section="disposiciones_generales",
    )


# ---------------------------------------------------------------------------
# Basic matching
# ---------------------------------------------------------------------------


class TestKeywordFilter:
    def test_keyword_match_in_title(self) -> None:
        """Keyword found in title → entry matches."""
        kf = KeywordFilter(["fotovoltaica"])
        entry = _make_entry(title="Convocatoria Fotovoltaica 2026")
        matched, rejected = kf.filter([entry])
        assert len(matched) == 1
        assert rejected == 0

    def test_keyword_match_in_description(self) -> None:
        """Keyword found in description (not title) → entry matches."""
        kf = KeywordFilter(["parque eólico"])
        entry = _make_entry(
            title="Anuncio de licitación",
            description="Contratación de aerogeneradores para parque eólico.",
        )
        matched, rejected = kf.filter([entry])
        assert len(matched) == 1
        assert rejected == 0

    def test_case_insensitive_match_upper(self) -> None:
        """Match is case-insensitive: keyword in lower, entry text in upper."""
        kf = KeywordFilter(["fotovoltaica"])
        entry = _make_entry(title="INSTALACIÓN FOTOVOLTAICA EN TENERIFE")
        matched, rejected = kf.filter([entry])
        assert len(matched) == 1

    def test_case_insensitive_match_mixed(self) -> None:
        """Mixed-case keyword matches mixed-case text."""
        kf = KeywordFilter(["Energía Solar"])
        entry = _make_entry(description="Proyecto de ENERGÍA SOLAR en Gran Canaria.")
        matched, rejected = kf.filter([entry])
        assert len(matched) == 1

    def test_no_match_returns_empty(self) -> None:
        """Entry with no keyword match is rejected."""
        kf = KeywordFilter(["fotovoltaica"])
        entry = _make_entry(
            title="Nombramiento de personal",
            description="Resolución de nombramiento de funcionarios.",
        )
        matched, rejected = kf.filter([entry])
        assert matched == []
        assert rejected == 1

    def test_multiple_entries_partitioned(self) -> None:
        """Filter correctly partitions a mixed list of entries."""
        kf = KeywordFilter(["fotovoltaica", "parque eólico"])
        entries = [
            _make_entry(title="Subvención fotovoltaica", guid="g1"),
            _make_entry(title="Nombramiento", description="nada relevante", guid="g2"),
            _make_entry(title="Parque Eólico Fuerteventura", guid="g3"),
        ]
        matched, rejected = kf.filter(entries)
        assert len(matched) == 2
        assert rejected == 1
        assert {e.guid for e in matched} == {"g1", "g3"}

    def test_empty_entries_list(self) -> None:
        """Empty entries list returns empty matched and 0 rejected."""
        kf = KeywordFilter(["fotovoltaica"])
        matched, rejected = kf.filter([])
        assert matched == []
        assert rejected == 0

    def test_empty_keyword_list_passes_all(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Empty keyword list → all entries pass, critical log emitted."""
        import logging

        entries = [
            _make_entry(title="Irrelevant entry", guid="g1"),
            _make_entry(title="Another irrelevant entry", guid="g2"),
        ]
        with caplog.at_level(logging.CRITICAL):
            kf = KeywordFilter([])
            matched, rejected = kf.filter(entries)

        assert len(matched) == 2
        assert rejected == 0
        # Critical warning should be logged on construction
        assert any("empty keyword list" in r.message.lower() for r in caplog.records)

    def test_entry_with_none_description(self) -> None:
        """Entry with None description does not crash the filter."""
        kf = KeywordFilter(["fotovoltaica"])
        entry = BocEntry(
            id=99,
            guid="guid-no-desc",
            title="Fotovoltaica en Lanzarote",
            link="https://example.com",
            description=None,
            section="anuncios",
        )
        matched, rejected = kf.filter([entry])
        assert len(matched) == 1

    def test_entry_with_none_title(self) -> None:
        """Entry with None title and keyword in description still matches."""
        kf = KeywordFilter(["energía solar"])
        entry = BocEntry(
            id=100,
            guid="guid-no-title",
            title=None,  # type: ignore[arg-type]
            link="https://example.com",
            description="Proyecto de energía solar aprobado.",
            section="anuncios",
        )
        matched, rejected = kf.filter([entry])
        assert len(matched) == 1


# ---------------------------------------------------------------------------
# Parametrized match / no-match
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "title, description, keywords, should_match",
    [
        # Positive cases
        ("subvención fotovoltaica", "", ["fotovoltaica"], True),
        ("", "parque eólico aprobado", ["parque eólico"], True),
        ("ALMACENAMIENTO ENERGÉTICO", "", ["almacenamiento energético"], True),
        ("hidrógeno verde", "H2", ["hidrógeno verde", "biomasa"], True),
        # Negative cases
        ("nombramiento", "personal administrativo", ["fotovoltaica"], False),
        ("", "", ["fotovoltaica"], False),
        ("licitación obras viales", "carreteras", ["solar", "eólico"], False),
    ],
)
def test_keyword_match_parametrized(
    title: str,
    description: str,
    keywords: list[str],
    should_match: bool,
) -> None:
    """Parametrized keyword match / no-match cases."""
    kf = KeywordFilter(keywords)
    entry = _make_entry(title=title, description=description)
    matched, rejected = kf.filter([entry])
    if should_match:
        assert len(matched) == 1
        assert rejected == 0
    else:
        assert matched == []
        assert rejected == 1


# ---------------------------------------------------------------------------
# Performance test (794 entries < 5 seconds)
# ---------------------------------------------------------------------------


def test_large_volume_performance() -> None:
    """794 entries filtered against 22 keywords in under 5 seconds."""
    keywords = [
        "fotovoltaica", "fotovoltaico", "energía solar", "energía renovable",
        "energías renovables", "planta solar", "parque solar", "parque eólico",
        "aerogenerador", "instalación solar", "autoconsumo", "almacenamiento energético",
        "batería energía", "hidrógeno verde", "biomasa", "geotérmica", "termosolar",
        "concentración solar", "comunidad energética", "red eléctrica",
        "conexión a red", "evacuación eléctrica",
    ]
    kf = KeywordFilter(keywords)

    # Build 794 entries: 20% with keywords, 80% without
    entries = []
    for i in range(794):
        if i % 5 == 0:
            entries.append(_make_entry(
                title=f"Subvención fotovoltaica número {i}",
                description="Instalación de paneles solares.",
                guid=f"guid-{i}",
            ))
        else:
            entries.append(_make_entry(
                title=f"Nombramiento de personal {i}",
                description="Resolución de nombramiento.",
                guid=f"guid-{i}",
            ))

    start = time.monotonic()
    matched, rejected = kf.filter(entries)
    elapsed = time.monotonic() - start

    assert elapsed < 5.0, f"Filter took {elapsed:.2f}s — exceeded 5s budget"
    assert len(matched) + rejected == 794
    assert len(matched) > 0
