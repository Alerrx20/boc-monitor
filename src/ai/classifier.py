"""Gemini AI relevance classifier with rate-limit handling and keyword-only fallback.

Architecture
------------
``GeminiClassifier.classify_batch`` iterates keyword-matched ``BocEntry``
objects and calls Gemini 2.5 Flash for each one:

- Rate limiting: ``asyncio.Semaphore(1)`` + 4-second inter-request sleep keeps
  throughput ≤ 15 RPM (free-tier limit).
- Retry: up to 3 attempts with exponential backoff (2s, 4s, 8s) on 429 /
  RESOURCE_EXHAUSTED errors.
- Quota exhaustion: when retries are exhausted the classifier switches to
  ``keyword-only`` mode for **all remaining** entries in the batch.
- Missing API key: if ``settings.gemini_api_key`` is empty the AI stage is
  skipped entirely and all entries are assigned ``method="keyword-only"``.
- Malformed JSON: if Gemini returns a response that cannot be parsed the entry
  is treated as ``keyword-only`` (safe fallback — do not drop).

After classification ``persist_relevance_checks`` inserts one ``RelevanceCheck``
row per result.  Keyword-rejected entries (not present in this stage) get no row.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.ai.prompts import SYSTEM_PROMPT, build_user_prompt
from src.config import Settings
from src.models.db import BocEntry, RelevanceCheck

logger = logging.getLogger(__name__)

# Backoff delays (seconds) for Gemini 429 / RESOURCE_EXHAUSTED retries
_BACKOFF_DELAYS: tuple[float, ...] = (2.0, 4.0, 8.0)

# Seconds between consecutive Gemini requests (= 1 / (15 RPM / 60s) = 4s)
_INTER_REQUEST_SLEEP: float = 4.0


@dataclass
class ClassificationResult:
    """Result of classifying a single ``BocEntry``.

    Attributes
    ----------
    entry_id:
        Database PK of the classified ``BocEntry``.
    method:
        How the classification was produced:
        ``"ai"``           – Gemini returned a valid JSON response.
        ``"keyword-only"`` – Gemini was unavailable, quota exhausted, or the
                             API key is absent; entry passes as relevant.
    is_relevant:
        Whether the entry should be included in the digest.
    score:
        Gemini relevance score (0.0–1.0), or ``None`` for keyword-only.
    reason:
        Gemini explanation, or ``None`` for keyword-only.
    category:
        Thematic bucket from Gemini (e.g. ``"subvenciones"``), or ``None``.
    ai_model:
        Model identifier used for the classification, or ``None``.
    """

    entry_id: int
    method: str  # "ai" | "keyword-only"
    is_relevant: bool
    score: float | None = field(default=None)
    reason: str | None = field(default=None)
    category: str | None = field(default=None)
    ai_model: str | None = field(default=None)


class GeminiClassifier:
    """Async Gemini 2.5 Flash relevance classifier.

    Parameters
    ----------
    settings:
        Application settings — provides ``gemini_api_key``, ``gemini_model``,
        and ``gemini_rpm_limit``.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model_name = settings.gemini_model
        # Semaphore(1) enforces single-concurrent-request to honour RPM cap
        self._semaphore = asyncio.Semaphore(1)
        self._client = None  # Lazily initialised in _get_client()

    def _get_client(self):  # type: ignore[return]
        """Lazily create and return the google-genai client.

        Returns
        -------
        google.genai.Client
            Configured client instance (cached after first call).
        """
        if self._client is None:
            try:
                import google.genai as genai  # type: ignore[import-untyped]

                self._client = genai.Client(api_key=self._settings.gemini_api_key)
            except ImportError as exc:
                raise ImportError(
                    "google-genai package is required. "
                    "Install it with: pip install google-genai"
                ) from exc
        return self._client

    async def classify_batch(
        self,
        entries: list[BocEntry],
        session: AsyncSession,
    ) -> list[ClassificationResult]:
        """Classify each entry in *entries* for PV/renewables relevance.

        If ``settings.gemini_api_key`` is empty the AI stage is skipped and
        all entries are returned as ``keyword-only``.

        When quota exhaustion is detected mid-batch, all remaining unprocessed
        entries are immediately assigned ``keyword-only`` without further API
        calls.

        Parameters
        ----------
        entries:
            Keyword-matched ``BocEntry`` objects from the filter stage.
            Each entry MUST have a non-None ``id`` (i.e. already flushed
            to the DB by ``dedup_and_persist``).
        session:
            Active async SQLAlchemy session for persisting
            ``RelevanceCheck`` records.

        Returns
        -------
        list[ClassificationResult]
            One result per input entry, in the same order.
        """
        if not entries:
            logger.info("No keyword-matched entries to classify")
            return []

        # ── Skip AI stage when API key is absent ────────────────────────────
        if not self._settings.gemini_api_key:
            logger.warning(
                "GEMINI_API_KEY is empty — skipping AI stage; "
                "all entries assigned keyword-only",
                extra={"entry_count": len(entries)},
            )
            results = [
                self._keyword_only_result(entry) for entry in entries
            ]
            await persist_relevance_checks(results, session)
            return results

        # ── AI classification loop ────────────────────────────────────────────
        results: list[ClassificationResult] = []
        quota_exhausted = False

        for idx, entry in enumerate(entries):
            if quota_exhausted:
                results.append(self._keyword_only_result(entry))
                continue

            result, exhausted = await self._classify_one(entry, idx)
            results.append(result)

            if exhausted:
                quota_exhausted = True
                logger.warning(
                    "Gemini quota exhausted — switching remaining entries to keyword-only",
                    extra={
                        "exhausted_at_index": idx,
                        "remaining": len(entries) - idx - 1,
                    },
                )

        # ── Persist all results ───────────────────────────────────────────────
        await persist_relevance_checks(results, session)
        return results

    async def _classify_one(
        self,
        entry: BocEntry,
        idx: int,
    ) -> tuple[ClassificationResult, bool]:
        """Send a single entry to Gemini and parse the response.

        Implements the 4-second inter-request sleep and 3-attempt retry
        with exponential backoff on 429 / RESOURCE_EXHAUSTED errors.

        Parameters
        ----------
        entry:
            The ``BocEntry`` to classify.
        idx:
            Zero-based index within the batch (used for sleep skip on first).

        Returns
        -------
        tuple[ClassificationResult, bool]
            ``(result, quota_exhausted)`` where ``quota_exhausted=True``
            indicates all future calls should be skipped.
        """
        async with self._semaphore:
            # Respect 15 RPM by sleeping before every request (except the first)
            if idx > 0:
                await asyncio.sleep(_INTER_REQUEST_SLEEP)

            user_prompt = build_user_prompt(entry)
            last_exc: Exception | None = None

            for attempt, delay in enumerate(_BACKOFF_DELAYS, start=1):
                try:
                    raw_text = await self._call_gemini(user_prompt)
                    result = self._parse_response(entry, raw_text)
                    logger.info(
                        "Gemini classified entry",
                        extra={
                            "entry_id": entry.id,
                            "is_relevant": result.is_relevant,
                            "method": result.method,
                            "attempt": attempt,
                        },
                    )
                    return result, False

                except _QuotaExhaustedError as exc:
                    logger.warning(
                        "Gemini quota exhausted",
                        extra={"entry_id": entry.id, "attempt": attempt, "error": str(exc)},
                    )
                    if attempt < len(_BACKOFF_DELAYS):
                        await asyncio.sleep(delay)
                        last_exc = exc
                    else:
                        # All retries exhausted → quota truly gone
                        return self._keyword_only_result(entry), True

                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Gemini call failed (non-quota error)",
                        extra={"entry_id": entry.id, "attempt": attempt, "error": str(exc)},
                    )
                    last_exc = exc
                    if attempt < len(_BACKOFF_DELAYS):
                        await asyncio.sleep(delay)

            # All retries exhausted by non-quota error → keyword-only (do not abort)
            logger.error(
                "Gemini classification failed after retries — falling back to keyword-only",
                extra={"entry_id": entry.id, "error": str(last_exc)},
            )
            return self._keyword_only_result(entry), False

    async def _call_gemini(self, user_prompt: str) -> str:
        """Send the prompt to Gemini and return the raw response text.

        Runs the blocking google-genai SDK call in a thread-pool executor
        so it does not block the asyncio event loop.

        Parameters
        ----------
        user_prompt:
            The formatted user-turn message to send.

        Returns
        -------
        str
            Raw text from the model response.

        Raises
        ------
        _QuotaExhaustedError
            When the API returns a 429 or RESOURCE_EXHAUSTED error.
        Exception
            Any other SDK or network-level error.
        """
        client = self._get_client()
        model = self._model_name

        def _sync_call() -> str:
            try:
                from google.genai import types  # type: ignore[import-untyped]

                response = client.models.generate_content(
                    model=model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.1,  # Low temp for consistent JSON output
                        max_output_tokens=512,
                    ),
                )
                return response.text or ""
            except Exception as exc:
                # Map quota / rate-limit errors to our internal type
                exc_str = str(exc).lower()
                if any(
                    marker in exc_str
                    for marker in ("429", "resource_exhausted", "quota", "rate limit")
                ):
                    raise _QuotaExhaustedError(str(exc)) from exc
                raise

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _sync_call)

    def _parse_response(
        self,
        entry: BocEntry,
        raw_text: str,
    ) -> ClassificationResult:
        """Parse Gemini's raw JSON response into a ``ClassificationResult``.

        On any parse failure (missing fields, invalid JSON, unexpected types)
        the entry is assigned ``method="keyword-only"`` as a safe fallback.

        Parameters
        ----------
        entry:
            The source entry (for ``entry_id`` and logging).
        raw_text:
            Raw text returned by the Gemini SDK.

        Returns
        -------
        ClassificationResult
            Parsed result or keyword-only fallback.
        """
        raw_text = raw_text.strip()

        # Strip markdown code fences if Gemini wrapped the JSON
        if raw_text.startswith("```"):
            lines = raw_text.splitlines()
            raw_text = "\n".join(
                line for line in lines if not line.startswith("```")
            ).strip()

        try:
            data: dict = json.loads(raw_text)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning(
                "Gemini returned malformed JSON — falling back to keyword-only",
                extra={
                    "entry_id": entry.id,
                    "raw_response": raw_text[:500],
                    "error": str(exc),
                },
            )
            return self._keyword_only_result(entry)

        # Validate required fields
        if "is_relevant" not in data:
            logger.warning(
                "Gemini JSON missing 'is_relevant' field — keyword-only fallback",
                extra={"entry_id": entry.id, "data": str(data)[:200]},
            )
            return self._keyword_only_result(entry)

        # Normalise is_relevant — handle string "true"/"false" from the model
        raw_relevant = data["is_relevant"]
        if isinstance(raw_relevant, str):
            is_relevant = raw_relevant.lower() in ("true", "1", "yes", "sí", "si")
        else:
            is_relevant = bool(raw_relevant)

        # Normalise score — must be float in [0.0, 1.0]
        raw_score = data.get("score")
        score: float | None = None
        if raw_score is not None:
            try:
                score = float(raw_score)
                score = max(0.0, min(1.0, score))  # clamp to valid range
            except (TypeError, ValueError):
                score = None

        return ClassificationResult(
            entry_id=entry.id,  # type: ignore[arg-type]
            method="ai",
            is_relevant=is_relevant,
            score=score,
            reason=str(data.get("reason") or "").strip() or None,
            category=str(data.get("category") or "").strip() or None,
            ai_model=self._model_name,
        )

    @staticmethod
    def _keyword_only_result(entry: BocEntry) -> ClassificationResult:
        """Build a keyword-only fallback ``ClassificationResult``.

        Keyword-only entries are always treated as relevant (safe fallback —
        do not silently drop).

        Parameters
        ----------
        entry:
            The ``BocEntry`` to assign as keyword-only.

        Returns
        -------
        ClassificationResult
            Keyword-only result with ``is_relevant=True``.
        """
        return ClassificationResult(
            entry_id=entry.id,  # type: ignore[arg-type]
            method="keyword-only",
            is_relevant=True,
        )


async def persist_relevance_checks(
    results: list[ClassificationResult],
    session: AsyncSession,
) -> None:
    """Insert one ``RelevanceCheck`` row per ``ClassificationResult``.

    Entries that were keyword-rejected (absent from *results*) get no row —
    this is intentional per the spec.

    On ``IntegrityError`` (duplicate ``entry_id`` from a previous run) the
    violation is logged and the existing record is kept.

    Parameters
    ----------
    results:
        AI or keyword-only classification results from ``classify_batch``.
    session:
        Active async SQLAlchemy session.  The caller commits.
    """
    if not results:
        logger.debug("No relevance checks to persist")
        return

    now = datetime.now(tz=timezone.utc)

    for result in results:
        check = RelevanceCheck(
            entry_id=result.entry_id,
            method=result.method,
            is_relevant=result.is_relevant,
            score=result.score,
            reason=result.reason,
            category=result.category,
            ai_model=result.ai_model,
            checked_at=now,
        )
        try:
            session.add(check)
            await session.flush()
        except IntegrityError:
            await session.rollback()
            logger.warning(
                "Duplicate RelevanceCheck for entry — existing record kept",
                extra={"entry_id": result.entry_id},
            )

    logger.info(
        "Relevance checks persisted",
        extra={
            "total": len(results),
            "ai": sum(1 for r in results if r.method == "ai"),
            "keyword_only": sum(1 for r in results if r.method == "keyword-only"),
            "relevant": sum(1 for r in results if r.is_relevant),
        },
    )


class _QuotaExhaustedError(Exception):
    """Internal signal: Gemini quota or rate-limit error that should trigger fallback."""
