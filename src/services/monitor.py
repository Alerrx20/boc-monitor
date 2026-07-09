"""Pipeline orchestrator for the BOC Monitor.

``run_pipeline()`` drives the full single-run lifecycle:

1. Load and validate settings (``pydantic-settings`` raises on missing vars).
2. Set up the database engine and verify connectivity (3 retries, 5s apart).
3. Stage 1 — Feed ingestion: fetch → parse → dedup and persist.
4. Stage 2 — Relevance filtering: keyword pre-filter → AI classifier.
5. Stage 3 — Digest notification: send (or skip/record) the HTML email.
6. Emit a structured summary log line.
7. Dispose the database engine and return an exit code (0 or 1).

Error boundaries
----------------
The orchestrator applies the error boundary table from the spec:

- Ingestion: partial feed failures are recoverable; all-feeds-fail or DB
  write failure is unrecoverable (exit 1).
- Filtering: quota exhaustion → keyword-only fallback (exit 0).
- Notification: Resend failure after retries → "failed" record, exit 0.
  Resend 401/403 or missing ``BOC_TO_EMAIL`` → unrecoverable (exit 1).
- Any stage: DB connection lost mid-run → unrecoverable (exit 1).
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone

from pydantic import ValidationError

from src.ai.classifier import GeminiClassifier, persist_relevance_checks
from src.config import Settings
from src.database import check_connection, close_engine, get_session, init_db
from src.feeds.fetcher import fetch_feeds
from src.feeds.parser import dedup_and_persist, parse_entries
from src.filters.keywords import KeywordFilter
from src.notifications.email import ResendAuthError, send_digest

logger = logging.getLogger(__name__)


class _JsonFormatter(logging.Formatter):
    """Emit each log record as a single-line JSON object.

    Fields
    ------
    timestamp : ISO-8601 string produced by ``logging.Formatter.formatTime``.
    level     : Record level name (e.g. ``"INFO"``).
    logger    : Logger name (dotted module path).
    message   : Formatted log message.
    exception : Formatted traceback string — only present when exc_info is set.

    Any key/value pairs passed via ``extra={}`` are merged into the top-level
    JSON object so structured fields are directly queryable by log aggregators.
    """

    # Keys that belong to the LogRecord itself and must not be re-emitted as
    # extra fields (they are already covered by the standard structured fields).
    _INTERNAL_ATTRS: frozenset[str] = frozenset({
        "name", "msg", "args", "levelname", "levelno", "pathname",
        "filename", "module", "exc_info", "exc_text", "stack_info",
        "lineno", "funcName", "created", "msecs", "relativeCreated",
        "thread", "threadName", "processName", "process", "taskName",
        "message", "asctime",
    })

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        record.message = record.getMessage()
        log_entry: dict[str, object] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.message,
        }

        # Merge any extra= fields passed by the caller
        for key, value in record.__dict__.items():
            if key not in self._INTERNAL_ATTRS:
                log_entry[key] = value

        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry, default=str, ensure_ascii=False)


def _configure_logging(level: int) -> None:
    """Configure the root logger with a JSON formatter on stdout.

    Idempotent: if a ``StreamHandler`` is already attached to the root logger
    this function replaces its formatter rather than adding a duplicate handler.

    Parameters
    ----------
    level:
        Numeric logging level (e.g. ``logging.INFO``).
    """
    root = logging.getLogger()
    root.setLevel(level)

    json_formatter = _JsonFormatter()

    if root.handlers:
        # Replace existing handlers' formatter (avoids duplicates on re-entry)
        for handler in root.handlers:
            handler.setFormatter(json_formatter)
        return

    handler = logging.StreamHandler()
    handler.setFormatter(json_formatter)
    root.addHandler(handler)


async def run_pipeline() -> int:
    """Orchestrate the full BOC monitoring pipeline.

    Returns
    -------
    int
        Exit code: ``0`` on success (including recoverable partial failures),
        ``1`` on unrecoverable errors.
    """
    pipeline_start = time.monotonic()

    # ── Collect pipeline metrics (populated as stages complete) ────────────────
    metrics: dict[str, object] = {
        "run_timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "feeds_fetched": 0,
        "feeds_succeeded": 0,
        "feeds_failed": 0,
        "entries_fetched": 0,
        "entries_new": 0,
        "entries_keyword_matched": 0,
        "entries_ai_classified": 0,
        "entries_relevant": 0,
        "digest_status": "unknown",
        "duration_seconds": 0.0,
    }

    # ── 0. Load and validate settings ─────────────────────────────────────────
    try:
        settings = Settings()
    except ValidationError as exc:
        missing = [e["loc"][0] for e in exc.errors() if e.get("type") == "missing"]
        logger.critical(
            "Missing required env vars — aborting pipeline",
            extra={"missing": missing, "error": str(exc)},
        )
        return 1

    # Configure logging with JSON formatter per design spec
    _configure_logging(settings.logging_level)

    logger.info("BOC Monitor pipeline starting", extra={"run_timestamp": metrics["run_timestamp"]})

    # ── 1. DB connectivity check ──────────────────────────────────────────────
    try:
        await init_db(settings)
        await check_connection(settings)
    except Exception as exc:
        logger.critical(
            "DB connection failed — aborting pipeline",
            extra={"error": str(exc)},
        )
        await close_engine()
        return 1

    # ── Stage 1: Feed ingestion ────────────────────────────────────────────────
    new_entries = []
    try:
        async with get_session(settings) as session:
            # 1a. Fetch all feeds in parallel
            responses = await fetch_feeds(settings)

            metrics["feeds_fetched"] = len(responses)
            metrics["feeds_succeeded"] = sum(1 for r in responses if r.ok)
            metrics["feeds_failed"] = sum(1 for r in responses if not r.ok)

            # Unrecoverable: all feeds failed
            if not any(r.ok for r in responses):
                logger.critical(
                    "All feeds failed — no entries to process; aborting pipeline",
                    extra={"failed_count": len(responses)},
                )
                await close_engine()
                return 1

            # 1b. Parse entries from successful responses
            candidates = parse_entries(responses)
            metrics["entries_fetched"] = len(candidates)

            # 1c. Dedup and persist new entries
            new_entries = await dedup_and_persist(candidates, session)
            metrics["entries_new"] = len(new_entries)

    except Exception as exc:
        logger.critical(
            "Feed ingestion stage failed — aborting pipeline",
            exc_info=True,
            extra={"stage": "boc-feed-ingestion", "error": str(exc)},
        )
        await close_engine()
        return 1

    # ── Stage 2: Relevance filtering ──────────────────────────────────────────
    relevant_entries = []
    relevant_checks = []
    try:
        async with get_session(settings) as session:
            # 2a. Keyword pre-filter
            kw_filter = KeywordFilter(settings.keywords)
            keyword_matched, rejected_count = kw_filter.filter(new_entries)
            metrics["entries_keyword_matched"] = len(keyword_matched)

            # 2b. AI classification (with keyword-only fallback on quota exhaustion)
            classifier = GeminiClassifier(settings)
            results = await classifier.classify_batch(keyword_matched, session)
            metrics["entries_ai_classified"] = len(results)

            # 2c. Collect relevant entries
            result_by_entry_id = {r.entry_id: r for r in results}
            for entry in keyword_matched:
                check = result_by_entry_id.get(entry.id)  # type: ignore[arg-type]
                if check and check.is_relevant:
                    relevant_entries.append(entry)
                    relevant_checks.append(check)

            metrics["entries_relevant"] = len(relevant_entries)

    except Exception as exc:
        # Filtering errors are recoverable — continue with empty relevant list
        logger.error(
            "Relevance filtering stage failed — continuing with empty relevant list",
            exc_info=True,
            extra={"stage": "relevance-filtering", "error": str(exc)},
        )

    # ── Stage 3: Digest notification ──────────────────────────────────────────
    try:
        async with get_session(settings) as session:
            notification = await send_digest(
                entries=relevant_entries,
                checks=relevant_checks,
                settings=settings,
                session=session,
            )
            metrics["digest_status"] = notification.status

    except ResendAuthError as exc:
        # Unrecoverable: bad credentials or missing BOC_TO_EMAIL
        logger.critical(
            "Digest notification failed with unrecoverable auth error — aborting pipeline",
            extra={"stage": "digest-notification", "error": str(exc)},
        )
        metrics["digest_status"] = "failed"
        _emit_summary(metrics, pipeline_start)
        await close_engine()
        return 1

    except Exception as exc:
        # DB or unexpected error in notification stage
        logger.error(
            "Digest notification stage failed with unexpected error",
            exc_info=True,
            extra={"stage": "digest-notification", "error": str(exc)},
        )
        metrics["digest_status"] = "failed"

    # ── Finalise ──────────────────────────────────────────────────────────────
    _emit_summary(metrics, pipeline_start)
    await close_engine()
    return 0


def _emit_summary(metrics: dict[str, object], pipeline_start: float) -> None:
    """Emit a structured summary log line for GitHub Actions capture.

    The summary contains all 8 required fields from the spec:
    run_timestamp, entries_fetched, entries_new, entries_keyword_matched,
    entries_ai_classified, entries_relevant, digest_status, duration_seconds.

    Parameters
    ----------
    metrics:
        Accumulated pipeline metric values.
    pipeline_start:
        ``time.monotonic()`` value from the start of the pipeline run.
    """
    duration = round(time.monotonic() - pipeline_start, 2)
    metrics["duration_seconds"] = duration

    logger.info(
        "Pipeline summary",
        extra={
            "run_timestamp": metrics["run_timestamp"],
            "feeds_fetched": metrics["feeds_fetched"],
            "feeds_succeeded": metrics["feeds_succeeded"],
            "feeds_failed": metrics["feeds_failed"],
            "entries_fetched": metrics["entries_fetched"],
            "entries_new": metrics["entries_new"],
            "entries_keyword_matched": metrics["entries_keyword_matched"],
            "entries_ai_classified": metrics["entries_ai_classified"],
            "entries_relevant": metrics["entries_relevant"],
            "digest_status": metrics["digest_status"],
            "duration_seconds": duration,
        },
    )
