"""Shared pytest fixtures for the BOC Monitor test suite.

All I/O (DB, HTTP, AI, email) is mocked — no real external connections are
made during the test suite.  Fixtures follow a hierarchy:

settings
  └── mock_session   (AsyncSession mock built from settings)
      └── used by parser, keyword, classifier, email, monitor tests

sample_rss_xml
  └── sample_feed_xml  (raw bytes from fixtures/sample_feed.xml)
      └── used by parser tests

boc_entry / relevant_entry / keyword_only_entry
  └── convenience ORM instances for unit tests
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.ai.classifier import ClassificationResult
from src.config import Settings
from src.models.db import BocEntry, Notification, RelevanceCheck

# ---------------------------------------------------------------------------
# Settings fixture
# ---------------------------------------------------------------------------

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture()
def mock_settings() -> Settings:
    """Return a minimal ``Settings`` instance with no real env vars required.

    Uses ``_env_file=None`` and explicit field values so tests never read
    the developer's ``.env`` file.
    """
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://test:test@localhost/test",
        gemini_api_key="test-gemini-key",
        resend_api_key="test-resend-key",
        boc_to_email="recipient@example.com",
        boc_from_email="BOC Monitor <boc@resend.dev>",
        keywords=["fotovoltaica", "energía solar", "parque eólico"],
        log_level="DEBUG",
    )


@pytest.fixture()
def mock_settings_no_gemini(mock_settings: Settings) -> Settings:
    """``Settings`` variant with empty ``gemini_api_key`` (keyword-only mode)."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=mock_settings.database_url,
        gemini_api_key="",  # triggers keyword-only fallback
        resend_api_key=mock_settings.resend_api_key,
        boc_to_email=mock_settings.boc_to_email,
        boc_from_email=mock_settings.boc_from_email,
        keywords=mock_settings.keywords,
        log_level="DEBUG",
    )


# ---------------------------------------------------------------------------
# Database session mock
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_session() -> AsyncMock:
    """Return a mock ``AsyncSession`` for use in unit tests.

    The mock supports:
    - ``execute()`` → returns a result mock with ``scalars()`` and ``scalar_one_or_none()``
    - ``add()`` / ``add_all()`` / ``flush()`` / ``commit()`` / ``rollback()``
    - async context manager protocol (``__aenter__`` / ``__aexit__``)
    """
    session = AsyncMock()

    # Default result: empty scalars
    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = []
    mock_result.scalar_one_or_none.return_value = None
    # For dedup_and_persist: iterate over rows to get existing GUIDs
    mock_result.__iter__ = lambda self: iter([])
    session.execute.return_value = mock_result

    session.add = MagicMock()
    session.add_all = MagicMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()

    # Support async context manager usage if needed
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)

    return session


# ---------------------------------------------------------------------------
# Sample RSS XML
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_feed_xml() -> bytes:
    """Return the content of ``tests/fixtures/sample_feed.xml`` as bytes."""
    path = FIXTURE_DIR / "sample_feed.xml"
    return path.read_bytes()


@pytest.fixture()
def sample_rss_xml() -> bytes:
    """Inline minimal RSS XML for quick unit tests (no file dependency)."""
    return b"""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>BOC - Disposiciones Generales</title>
    <link>https://www.gobiernodecanarias.org/boc/</link>
    <description>Boletín Oficial de Canarias</description>
    <item>
      <title>Orden de subvención fotovoltaica</title>
      <link>https://www.gobiernodecanarias.org/boc/2026/001/001.html</link>
      <guid>https://www.gobiernodecanarias.org/boc/2026/001/001.html</guid>
      <description>Convocatoria de subvenciones para instalaciones fotovoltaicas.</description>
      <pubDate>Wed, 08 Jul 2026 08:00:00 +0000</pubDate>
      <author>Consejería de Transición Ecológica</author>
    </item>
    <item>
      <title>Nombramiento de personal administrativo</title>
      <link>https://www.gobiernodecanarias.org/boc/2026/001/002.html</link>
      <guid>https://www.gobiernodecanarias.org/boc/2026/001/002.html</guid>
      <description>Nombramiento de funcionarios.</description>
      <pubDate>Wed, 08 Jul 2026 08:00:00 +0000</pubDate>
    </item>
  </channel>
</rss>
"""


# ---------------------------------------------------------------------------
# BocEntry fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def boc_entry() -> BocEntry:
    """A ``BocEntry`` with all fields populated."""
    return BocEntry(
        id=1,
        guid="https://www.gobiernodecanarias.org/boc/2026/001/001.html",
        title="Orden de subvención fotovoltaica",
        link="https://www.gobiernodecanarias.org/boc/2026/001/001.html",
        description="Convocatoria de subvenciones para instalaciones fotovoltaicas.",
        section="disposiciones_generales",
        department="Consejería de Transición Ecológica",
        pub_date=dt.datetime(2026, 7, 8, 8, 0, 0, tzinfo=dt.timezone.utc),
    )


@pytest.fixture()
def boc_entry_no_date() -> BocEntry:
    """A ``BocEntry`` with ``pub_date=None``."""
    return BocEntry(
        id=2,
        guid="https://www.gobiernodecanarias.org/boc/2026/001/003.html",
        title="Resolución sobre energía solar",
        link="https://www.gobiernodecanarias.org/boc/2026/001/003.html",
        description="Sobre instalaciones de energía solar.",
        section="otras_resoluciones",
        department=None,
        pub_date=None,
    )


@pytest.fixture()
def ai_check(boc_entry: BocEntry) -> ClassificationResult:
    """An AI-classified ``ClassificationResult`` (relevant)."""
    return ClassificationResult(
        entry_id=boc_entry.id,
        method="ai",
        is_relevant=True,
        score=0.92,
        reason="Convocatoria directamente relacionada con instalaciones fotovoltaicas.",
        category="subvenciones",
        ai_model="gemini-2.5-flash",
    )


@pytest.fixture()
def keyword_only_check(boc_entry: BocEntry) -> ClassificationResult:
    """A keyword-only ``ClassificationResult``."""
    return ClassificationResult(
        entry_id=boc_entry.id,
        method="keyword-only",
        is_relevant=True,
    )


@pytest.fixture()
def sent_notification() -> Notification:
    """A ``Notification`` with ``status="sent"``."""
    return Notification(
        id=1,
        digest_date=dt.date.today(),
        entry_count=5,
        status="sent",
        resend_id="resend-abc123",
        sent_at=dt.datetime.now(tz=dt.timezone.utc),
    )
