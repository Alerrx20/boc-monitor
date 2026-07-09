"""Tests for src/ai/classifier.py — Gemini AI classifier with fallbacks.

Mocks ``google.genai`` (the new SDK, NOT ``google.generativeai``).

Covers:
- Valid JSON relevant response → ClassificationResult(method="ai", is_relevant=True)
- Valid JSON not-relevant response → ClassificationResult(method="ai", is_relevant=False)
- Malformed JSON → keyword-only fallback (is_relevant=True)
- Empty gemini_api_key → skip AI, all entries keyword-only
- Quota exhaustion mid-batch → keyword-only for remainder
- persist_relevance_checks: inserts correct RelevanceCheck rows
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.ai.classifier import (
    ClassificationResult,
    GeminiClassifier,
    persist_relevance_checks,
)
from src.config import Settings
from src.models.db import BocEntry, RelevanceCheck


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_entry(id_: int = 1, title: str = "Subvención fotovoltaica") -> BocEntry:
    return BocEntry(
        id=id_,
        guid=f"guid-{id_}",
        title=title,
        link="https://example.com",
        description="Instalación fotovoltaica en Canarias.",
        section="disposiciones_generales",
    )


def _make_genai_response(text: str) -> MagicMock:
    """Return a mock google.genai response object."""
    mock_resp = MagicMock()
    mock_resp.text = text
    return mock_resp


def _relevant_json() -> str:
    return json.dumps({
        "is_relevant": True,
        "reason": "Convocatoria directamente relacionada con fotovoltaica.",
        "score": 0.92,
        "category": "subvenciones",
    })


def _not_relevant_json() -> str:
    return json.dumps({
        "is_relevant": False,
        "reason": "No tiene relación con energías renovables.",
        "score": 0.05,
        "category": "otros",
    })


# ---------------------------------------------------------------------------
# GeminiClassifier tests
# ---------------------------------------------------------------------------


class TestGeminiClassifier:
    """Tests for GeminiClassifier.classify_batch."""

    @patch("src.ai.classifier.asyncio.sleep", new_callable=AsyncMock)
    async def test_valid_json_relevant_response(
        self,
        mock_sleep: AsyncMock,
        mock_settings: Settings,
        mock_session: AsyncMock,
    ) -> None:
        """Valid JSON with is_relevant=True → AI result with correct fields."""
        entry = _make_entry(id_=1)
        classifier = GeminiClassifier(mock_settings)

        # Mock the google.genai client
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _make_genai_response(
            _relevant_json()
        )
        classifier._client = mock_client

        with patch("src.ai.classifier.asyncio.get_event_loop") as mock_loop:
            mock_loop.return_value.run_in_executor = AsyncMock(
                return_value=_relevant_json()
            )
            results = await classifier.classify_batch([entry], mock_session)

        assert len(results) == 1
        r = results[0]
        assert r.method == "ai"
        assert r.is_relevant is True
        assert r.score == pytest.approx(0.92)
        assert "fotovoltaica" in r.reason
        assert r.category == "subvenciones"
        assert r.ai_model == mock_settings.gemini_model

    @patch("src.ai.classifier.asyncio.sleep", new_callable=AsyncMock)
    async def test_valid_json_not_relevant_response(
        self,
        mock_sleep: AsyncMock,
        mock_settings: Settings,
        mock_session: AsyncMock,
    ) -> None:
        """Valid JSON with is_relevant=False → AI result marked not relevant."""
        entry = _make_entry(id_=1)
        classifier = GeminiClassifier(mock_settings)

        with patch("src.ai.classifier.asyncio.get_event_loop") as mock_loop:
            mock_loop.return_value.run_in_executor = AsyncMock(
                return_value=_not_relevant_json()
            )
            results = await classifier.classify_batch([entry], mock_session)

        assert len(results) == 1
        r = results[0]
        assert r.method == "ai"
        assert r.is_relevant is False
        assert r.score == pytest.approx(0.05)

    @patch("src.ai.classifier.asyncio.sleep", new_callable=AsyncMock)
    async def test_malformed_json_falls_back_to_keyword_only(
        self,
        mock_sleep: AsyncMock,
        mock_settings: Settings,
        mock_session: AsyncMock,
    ) -> None:
        """Malformed JSON response → keyword-only fallback (is_relevant=True)."""
        entry = _make_entry(id_=1)
        classifier = GeminiClassifier(mock_settings)

        with patch("src.ai.classifier.asyncio.get_event_loop") as mock_loop:
            mock_loop.return_value.run_in_executor = AsyncMock(
                return_value="THIS IS NOT JSON {{{{"
            )
            results = await classifier.classify_batch([entry], mock_session)

        assert len(results) == 1
        r = results[0]
        assert r.method == "keyword-only"
        assert r.is_relevant is True
        assert r.score is None
        assert r.reason is None

    async def test_empty_gemini_api_key_skips_ai(
        self,
        mock_settings_no_gemini: Settings,
        mock_session: AsyncMock,
    ) -> None:
        """Empty gemini_api_key → all entries get keyword-only result."""
        entries = [_make_entry(id_=i) for i in range(1, 4)]
        classifier = GeminiClassifier(mock_settings_no_gemini)

        results = await classifier.classify_batch(entries, mock_session)

        assert len(results) == 3
        for r in results:
            assert r.method == "keyword-only"
            assert r.is_relevant is True

    async def test_empty_entries_returns_empty(
        self,
        mock_settings: Settings,
        mock_session: AsyncMock,
    ) -> None:
        """Empty entries list returns empty results without any API call."""
        classifier = GeminiClassifier(mock_settings)
        classifier._client = MagicMock()  # should NOT be called

        results = await classifier.classify_batch([], mock_session)

        assert results == []
        classifier._client.models.generate_content.assert_not_called()

    @patch("src.ai.classifier.asyncio.sleep", new_callable=AsyncMock)
    async def test_quota_exhaustion_mid_batch_uses_keyword_only_for_remainder(
        self,
        mock_sleep: AsyncMock,
        mock_settings: Settings,
        mock_session: AsyncMock,
    ) -> None:
        """Quota exhaustion on entry N → entries N+1..end get keyword-only."""
        entries = [_make_entry(id_=i) for i in range(1, 5)]  # 4 entries
        classifier = GeminiClassifier(mock_settings)

        # First entry succeeds (relevant), second triggers quota exhaustion
        # (simulated by raising _QuotaExhaustedError after all retries)
        call_count = 0

        async def fake_run_in_executor(_pool, fn):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _relevant_json()
            # Simulate quota exhaustion — raise the private exception
            from src.ai.classifier import _QuotaExhaustedError
            raise _QuotaExhaustedError("quota exceeded")

        with patch("src.ai.classifier.asyncio.get_event_loop") as mock_loop:
            mock_loop.return_value.run_in_executor = fake_run_in_executor
            results = await classifier.classify_batch(entries, mock_session)

        assert len(results) == 4
        # First entry: AI result
        assert results[0].method == "ai"
        assert results[0].is_relevant is True
        # Remaining entries: keyword-only
        for r in results[1:]:
            assert r.method == "keyword-only"
            assert r.is_relevant is True

    @patch("src.ai.classifier.asyncio.sleep", new_callable=AsyncMock)
    async def test_string_true_is_relevant_normalised(
        self,
        mock_sleep: AsyncMock,
        mock_settings: Settings,
        mock_session: AsyncMock,
    ) -> None:
        """Gemini returning is_relevant='true' (string) is normalised to True."""
        entry = _make_entry(id_=1)
        classifier = GeminiClassifier(mock_settings)

        response_json = json.dumps({
            "is_relevant": "true",
            "reason": "Relevante.",
            "score": 0.8,
            "category": "subvenciones",
        })

        with patch("src.ai.classifier.asyncio.get_event_loop") as mock_loop:
            mock_loop.return_value.run_in_executor = AsyncMock(return_value=response_json)
            results = await classifier.classify_batch([entry], mock_session)

        assert results[0].is_relevant is True
        assert results[0].method == "ai"

    @patch("src.ai.classifier.asyncio.sleep", new_callable=AsyncMock)
    async def test_missing_is_relevant_field_falls_back_to_keyword_only(
        self,
        mock_sleep: AsyncMock,
        mock_settings: Settings,
        mock_session: AsyncMock,
    ) -> None:
        """JSON missing 'is_relevant' field → keyword-only fallback."""
        entry = _make_entry(id_=1)
        classifier = GeminiClassifier(mock_settings)

        response_json = json.dumps({"reason": "Sin campo relevante.", "score": 0.5})

        with patch("src.ai.classifier.asyncio.get_event_loop") as mock_loop:
            mock_loop.return_value.run_in_executor = AsyncMock(return_value=response_json)
            results = await classifier.classify_batch([entry], mock_session)

        assert results[0].method == "keyword-only"


# ---------------------------------------------------------------------------
# persist_relevance_checks tests
# ---------------------------------------------------------------------------


class TestPersistRelevanceChecks:
    async def test_inserts_one_row_per_result(self, mock_session: AsyncMock) -> None:
        """Each ClassificationResult produces one RelevanceCheck insert."""
        results = [
            ClassificationResult(
                entry_id=1, method="ai", is_relevant=True,
                score=0.9, reason="Relevant.", category="subvenciones",
                ai_model="gemini-2.5-flash",
            ),
            ClassificationResult(
                entry_id=2, method="keyword-only", is_relevant=True,
            ),
        ]

        await persist_relevance_checks(results, mock_session)

        assert mock_session.add.call_count == 2
        # Verify the objects added are RelevanceCheck instances
        for call in mock_session.add.call_args_list:
            check = call[0][0]
            assert isinstance(check, RelevanceCheck)

    async def test_empty_results_does_not_add(self, mock_session: AsyncMock) -> None:
        """Empty results list skips all DB operations."""
        await persist_relevance_checks([], mock_session)
        mock_session.add.assert_not_called()

    async def test_integrity_error_rolls_back_and_continues(
        self, mock_session: AsyncMock
    ) -> None:
        """IntegrityError on a duplicate entry_id is caught and logged."""
        from sqlalchemy.exc import IntegrityError

        results = [
            ClassificationResult(entry_id=1, method="ai", is_relevant=True),
        ]

        mock_session.flush.side_effect = IntegrityError(
            statement=None, params=None, orig=Exception("duplicate key")
        )

        # Should not raise — IntegrityError is caught internally
        await persist_relevance_checks(results, mock_session)
        mock_session.rollback.assert_called_once()
