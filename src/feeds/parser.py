"""RSS feed parser and GUID-based deduplication.

Responsibilities
----------------
1. ``parse_entries``  — convert ``FeedResponse`` objects into ``BocEntry`` instances
   using ``feedparser`` for RSS parsing and BeautifulSoup for HTML stripping.
2. ``dedup_and_persist`` — query the DB for already-seen GUIDs and INSERT only
   the new ones, returning only the freshly-inserted entries for downstream use.
"""

from __future__ import annotations

import datetime as dt
import logging
from email.utils import parsedate_to_datetime

import feedparser
from bs4 import BeautifulSoup
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.feeds.fetcher import FeedResponse
from src.models.db import BocEntry

logger = logging.getLogger(__name__)


def _strip_html(html: str) -> str:
    """Strip HTML tags from *html* and return plain text.

    Uses BeautifulSoup with the ``lxml`` parser for speed and robustness.
    Falls back gracefully to ``html.parser`` if ``lxml`` is unavailable.

    Parameters
    ----------
    html:
        Raw HTML string (may be empty).

    Returns
    -------
    str
        Plain-text representation with leading/trailing whitespace removed.
    """
    if not html:
        return ""
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:  # noqa: BLE001 — lxml not available, fall back
        soup = BeautifulSoup(html, "html.parser")
    return soup.get_text(separator=" ", strip=True)


def _parse_pub_date(entry: feedparser.FeedParserDict) -> dt.datetime | None:
    """Extract and parse the ``published_parsed`` field from a feedparser entry.

    Feedparser normalises ``pubDate`` into a ``time.struct_time`` stored in
    ``entry.published_parsed``.  We convert it to a timezone-aware UTC
    ``datetime``.  If the field is missing or malformed, ``None`` is returned
    (not an error — the entry still proceeds downstream).

    Parameters
    ----------
    entry:
        A single feedparser entry dict.

    Returns
    -------
    datetime | None
        UTC-aware datetime, or ``None`` on missing / unparseable value.
    """
    # Try the pre-parsed struct_time first (feedparser's preferred field)
    if entry.get("published_parsed"):
        try:
            import calendar
            ts = calendar.timegm(entry.published_parsed)
            return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc)
        except Exception:  # noqa: BLE001
            pass

    # Fall back to raw string parsing via email.utils
    raw = entry.get("published") or entry.get("updated")
    if raw:
        try:
            return parsedate_to_datetime(raw)
        except Exception:  # noqa: BLE001
            pass

    return None


def _parse_single_entry(
    feed_entry: feedparser.FeedParserDict,
    section: str,
) -> BocEntry | None:
    """Convert one feedparser entry into a ``BocEntry`` instance.

    Entries with missing or empty GUIDs are skipped (warning logged).

    Parameters
    ----------
    feed_entry:
        A single feedparser entry from ``feed.entries``.
    section:
        The BOC section name the entry originated from.

    Returns
    -------
    BocEntry | None
        A transient (not yet persisted) ``BocEntry``, or ``None`` if the
        entry should be skipped.
    """
    guid: str = (feed_entry.get("id") or feed_entry.get("guid") or "").strip()
    if not guid:
        logger.warning(
            "Skipping entry with missing or empty guid",
            extra={"section": section, "title": feed_entry.get("title", "")[:80]},
        )
        return None

    title: str = (feed_entry.get("title") or "").strip()
    link: str = (feed_entry.get("link") or "").strip()

    # RSS descriptions often contain HTML — strip to plain text for filtering
    raw_description: str = (
        feed_entry.get("summary") or feed_entry.get("description") or ""
    )
    description = _strip_html(raw_description) if raw_description else ""

    # ``author`` / ``author_detail`` can carry the publishing department
    department: str | None = feed_entry.get("author") or None

    pub_date = _parse_pub_date(feed_entry)

    return BocEntry(
        guid=guid,
        title=title,
        link=link,
        description=description,
        section=section,
        department=department,
        pub_date=pub_date,
    )


def parse_entries(responses: list[FeedResponse]) -> list[BocEntry]:
    """Parse all successful ``FeedResponse`` objects into ``BocEntry`` candidates.

    Skips failed fetch responses (``response.ok == False``).
    Skips individual entries with missing GUIDs (logs a warning per skipped entry).
    Sets ``pub_date = None`` for entries with malformed dates (not an error).

    Parameters
    ----------
    responses:
        List of fetch results from ``fetch_feeds``.

    Returns
    -------
    list[BocEntry]
        Transient (not yet persisted) ``BocEntry`` instances ready for dedup.
    """
    entries: list[BocEntry] = []
    total_skipped_guid = 0

    for response in responses:
        if not response.ok:
            logger.debug(
                "Skipping failed feed response",
                extra={"section": response.section, "error": response.error},
            )
            continue

        try:
            feed = feedparser.parse(response.content)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "feedparser raised an exception",
                extra={"section": response.section, "error": str(exc)},
            )
            continue

        feed_entries = feed.get("entries", [])
        section_count = 0
        section_skipped = 0

        for feed_entry in feed_entries:
            entry = _parse_single_entry(feed_entry, response.section)
            if entry is None:
                section_skipped += 1
                total_skipped_guid += 1
            else:
                entries.append(entry)
                section_count += 1

        logger.info(
            "Feed parsed",
            extra={
                "section": response.section,
                "parsed": section_count,
                "skipped_guid": section_skipped,
            },
        )

    logger.info(
        "All feeds parsed",
        extra={
            "total_parsed": len(entries),
            "total_skipped_guid": total_skipped_guid,
        },
    )

    return entries


async def dedup_and_persist(
    entries: list[BocEntry],
    session: AsyncSession,
) -> list[BocEntry]:
    """Insert only entries whose GUID is not already in ``boc_entries``.

    Algorithm
    ---------
    1. Collect all GUIDs from *entries*.
    2. Query DB for existing GUIDs in a single IN query.
    3. Filter *entries* to the new ones only.
    4. Bulk-add all new entries to the session (flushed, not yet committed).
    5. Return the new entries (with their assigned DB ids after flush).

    Parameters
    ----------
    entries:
        Transient ``BocEntry`` instances from ``parse_entries``.
    session:
        Active async SQLAlchemy session.  The caller is responsible for
        committing or rolling back.

    Returns
    -------
    list[BocEntry]
        Only the entries that were newly inserted; duplicates are excluded.
    """
    if not entries:
        logger.info("No entries to dedup — pipeline continues with empty list")
        return []

    candidate_guids = [e.guid for e in entries]

    # Single bulk query for all existing GUIDs
    result = await session.execute(
        select(BocEntry.guid).where(BocEntry.guid.in_(candidate_guids))
    )
    existing_guids: set[str] = {row[0] for row in result}

    new_entries: list[BocEntry] = []
    skipped_guids: list[str] = []

    for entry in entries:
        if entry.guid in existing_guids:
            skipped_guids.append(entry.guid)
        else:
            new_entries.append(entry)
            existing_guids.add(entry.guid)  # prevent duplicates within this batch

    if skipped_guids:
        logger.debug(
            "Duplicate GUIDs skipped",
            extra={"count": len(skipped_guids), "guids": skipped_guids[:10]},
        )

    if new_entries:
        session.add_all(new_entries)
        await session.flush()  # assigns DB ids without committing

    logger.info(
        "Dedup and persist complete",
        extra={
            "candidates": len(entries),
            "new": len(new_entries),
            "skipped": len(skipped_guids),
        },
    )

    return new_entries
