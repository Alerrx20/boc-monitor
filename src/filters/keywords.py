"""Keyword pre-filter for BOC entries.

Applies a fast, case-insensitive keyword match against each entry's ``title``
and ``description`` before any AI call is made.  Entries that match at least
one keyword from the configured list proceed to the AI classification stage.
Entries with no keyword match are discarded — no ``RelevanceCheck`` record is
created for them.

Performance
-----------
The implementation is a simple O(n * k) string scan that runs entirely in
memory.  On the observed peak volume (794 entries × ~22 keywords) it
completes well under the 5-second budget required by the spec.
"""

from __future__ import annotations

import logging

from src.models.db import BocEntry

logger = logging.getLogger(__name__)


class KeywordFilter:
    """Case-insensitive keyword pre-filter.

    Parameters
    ----------
    keywords:
        List of PV/renewables keywords to match against.  An empty list
        disables the pre-filter (all entries pass through — logged as
        CRITICAL misconfig).
    """

    def __init__(self, keywords: list[str]) -> None:
        # Normalise once at construction time — avoids repeated .lower() per entry
        self._keywords_lower: list[str] = [kw.lower() for kw in keywords]

        if not self._keywords_lower:
            logger.critical(
                "KeywordFilter initialised with an empty keyword list — "
                "ALL entries will pass the pre-filter (possible misconfiguration)"
            )

    def filter(self, entries: list[BocEntry]) -> tuple[list[BocEntry], int]:
        """Partition *entries* into keyword-matched and rejected buckets.

        Performs case-insensitive substring search against the concatenation of
        each entry's ``title`` and ``description``.  An entry is matched when
        at least one keyword appears in either field.

        Parameters
        ----------
        entries:
            New ``BocEntry`` objects from the dedup/persist stage.

        Returns
        -------
        tuple[list[BocEntry], int]
            A 2-tuple of ``(matched_entries, rejected_count)`` where
            ``matched_entries`` is the list of entries that passed the filter
            and ``rejected_count`` is the number of entries discarded.
        """
        if not self._keywords_lower:
            # Empty keyword list — all entries pass (misconfiguration)
            logger.warning(
                "Keyword pre-filter bypassed: empty keyword list",
                extra={"total_entries": len(entries), "matched": len(entries)},
            )
            return list(entries), 0

        matched: list[BocEntry] = []
        rejected_count: int = 0

        for entry in entries:
            if self._matches(entry):
                matched.append(entry)
            else:
                rejected_count += 1

        logger.info(
            "Keyword pre-filter complete",
            extra={
                "total": len(entries),
                "matched": len(matched),
                "rejected": rejected_count,
            },
        )

        return matched, rejected_count

    def _matches(self, entry: BocEntry) -> bool:
        """Return ``True`` if *entry* contains at least one configured keyword.

        The check is case-insensitive and searches both ``title`` and
        ``description`` (concatenated with a space separator).

        Parameters
        ----------
        entry:
            A single ``BocEntry`` to evaluate.

        Returns
        -------
        bool
            ``True`` when any keyword is found in the entry text.
        """
        haystack = (
            f"{entry.title or ''} {entry.description or ''}".lower()
        )

        return any(kw in haystack for kw in self._keywords_lower)
