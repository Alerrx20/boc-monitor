# Tasks: BOC Monitor MVP

## Review Workload Forecast

| Field | Value |
|-------|-------|
| Estimated changed lines | 1,200–1,500 (24 new files, greenfield) |
| 400-line budget risk | High |
| Chained PRs recommended | Yes |
| Suggested split | PR 1 (foundation) → PR 2 (ingestion + filter) → PR 3 (notification + pipeline) |
| Delivery strategy | ask-always |
| Chain strategy | stacked-to-main |

Decision needed before apply: Yes
Chained PRs recommended: Yes
Chain strategy: stacked-to-main
400-line budget risk: High

### Suggested Work Units

| Unit | Goal | Likely PR | Notes |
|------|------|-----------|-------|
| 1 | Project scaffold + config + DB models + schema | PR 1 | Base of all other tasks; targets `main` |
| 2 | Feed ingestion + keyword filter + AI classifier | PR 2 | Depends on PR 1; data pipeline core |
| 3 | Digest email + pipeline orchestration + CI workflow | PR 3 | Depends on PR 2; closes MVP loop |

> ⚠️ **Decision required**: Choose chain strategy before `sdd-apply` starts.
> - **Stacked PRs to main** — each PR merges to main; fast iteration.
> - **Feature Branch Chain** — `feature/boc-monitor-mvp` accumulates all; only tracker merges to main.
> - **size:exception** — single PR with maintainer approval (not recommended at 1,200+ lines).

---

## Phase 1: Project Scaffold & Configuration
> **Work Unit 1 / PR 1** — foundation all other tasks depend on

- [x] 1.1 Create `pyproject.toml` with project metadata and `pytest-asyncio` config (`asyncio_mode = "auto"`) — no spec req but required for CI
- [x] 1.2 Create `requirements.txt` with all runtime deps: `feedparser`, `httpx`, `beautifulsoup4`, `lxml`, `google-genai`, `resend`, `sqlalchemy[asyncio]`, `asyncpg`, `pydantic-settings`
- [x] 1.3 Create `requirements-dev.txt`: `pytest`, `pytest-asyncio`, `pytest-cov`, `respx`
- [x] 1.4 Create `.env.example` documenting 5 required env vars: `DATABASE_URL`, `GEMINI_API_KEY`, `RESEND_API_KEY`, `BOC_FROM_EMAIL`, `BOC_TO_EMAIL` — satisfies `monitor-pipeline § Env Var Validation`
- [x] 1.5 Create `src/__init__.py`, `src/models/__init__.py`, `src/feeds/__init__.py`, `src/filters/__init__.py`, `src/ai/__init__.py`, `src/notifications/__init__.py`, `src/services/__init__.py` — package markers
- [x] 1.6 Create `src/config.py`: `Settings(BaseSettings)` with all fields per design interface; include `boc_feed_sections` list (4 feeds), `boc_feed_base_url`, PV/renewables placeholder keyword list, `gemini_model`, `gemini_rpm_limit`, `http_timeout`, `db_pool_size` — satisfies `monitor-pipeline § Env Var Validation`
- [x] 1.7 Create `src/models/db.py`: `BocEntry`, `RelevanceCheck`, `Notification` SQLAlchemy ORM models with all fields from spec data models; `BocEntry.guid` unique constraint; `Notification.run_date` unique constraint; `RelevanceCheck.entry_id` FK → `BocEntry` — satisfies all 3 spec data model references
- [x] 1.8 Create `src/database.py`: async engine (`create_async_engine`), `async_sessionmaker`, `init_db()` for `metadata.create_all()`, `pool_pre_ping=True`, `pool_size=3`, `pool_timeout=30`; `check_connection()` with 3 retries / 5s apart — satisfies `monitor-pipeline § DB Connectivity Check`

**Verification**: `python -c "from src.config import Settings; from src.models.db import BocEntry, RelevanceCheck, Notification"` exits 0 with valid env vars set.

---

## Phase 2: Feed Ingestion Capability
> **Work Unit 1 / PR 1** (continues)

- [x] 2.1 Create `src/feeds/fetcher.py`: `FeedResponse` dataclass; `fetch_feeds(settings) → list[FeedResponse]` using `httpx.AsyncClient` with `asyncio.gather`; handle HTTP 4xx/5xx as partial failure (log + continue); handle timeout (log + zero entries) — satisfies `boc-feed-ingestion § Multi-Feed Parallel Fetch`, all 3 scenarios
- [x] 2.2 Create `src/feeds/parser.py`: `parse_entries(responses) → list[BocEntry]` using `feedparser`; strip HTML from `description` via BeautifulSoup; skip entries with empty/missing `guid` (warn log); set `pub_date = None` on malformed date (not an error) — satisfies `boc-feed-ingestion § RSS Entry Parsing`, all 3 scenarios
- [x] 2.3 Add `dedup_and_persist(entries, session) → list[BocEntry]` to `src/feeds/parser.py` (or `src/services/ingestion.py`): bulk-query existing `guid`s; INSERT new only; debug-log skipped `guid`s; return only new entries — satisfies `boc-feed-ingestion § Deduplication by GUID`, all 3 scenarios
- [x] 2.4 Add structured logging across fetcher + parser: per-feed counts, total parsed, total deduped (skipped), total new — satisfies `boc-feed-ingestion § Structured Logging`

**Verification**: Unit test `tests/test_parser.py` — parse fixture RSS XML → correct `BocEntry` fields; HTML stripped; missing guid skipped.

---

## Phase 3: Relevance Filtering Capability
> **Work Unit 2 / PR 2**

- [x] 3.1 Create `src/filters/keywords.py`: `KeywordFilter(keywords: list[str])`; `filter(entries) → tuple[list[BocEntry], int]`; case-insensitive match against `title + description`; return `(matched, rejected_count)`; log counts — satisfies `relevance-filtering § Keyword Pre-Filter`, scenarios 1–3
- [x] 3.2 Create `src/ai/prompts.py`: `SYSTEM_PROMPT` constant; `build_user_prompt(entry: BocEntry) → str` — no spec req directly but required by classifier
- [x] 3.3 Create `src/ai/classifier.py`: `ClassificationResult` dataclass; `GeminiClassifier(settings)`; `classify_batch(entries, session) → list[ClassificationResult]`; `asyncio.Semaphore(1)` + 4s inter-request sleep = 15 RPM; parse JSON response (`is_relevant`, `reason`); normalize `"true"` → `True`; on malformed JSON → `keyword-only` fallback; on quota exhaustion (ResourceExhausted / 429 after 3 retries) → all remaining → `keyword-only`; skip AI stage if `gemini_api_key` is empty — satisfies `relevance-filtering § Gemini AI Classification` (all 4 scenarios) + `§ Quota Exhaustion Fallback` (both scenarios)
- [x] 3.4 Add `persist_relevance_checks(results, session)` in classifier or service layer: INSERT `RelevanceCheck` for every AI or keyword-only result; no insert for keyword-rejected entries — satisfies `relevance-filtering § Relevance Check Persistence`

**Verification**: Unit test `tests/test_keywords.py` — parametrized: match / no-match / empty keyword list. Unit test `tests/test_classifier.py` — mock Gemini: valid JSON / malformed JSON / quota exhaustion path.

---

## Phase 4: Digest Notification Capability
> **Work Unit 2 / PR 2** (continues)

- [x] 4.1 Create `src/notifications/templates.py`: `render_digest_html(entries, checks, date, has_quota_warning) → str`; show AI `reason` for `method="ai"` entries; keyword-only flag text for `method="keyword-only"`; quota-warning banner if any `keyword-only`; "Fecha desconocida" for `None` pub_date; truncate at 50 entries with "... and N more" footer — satisfies `digest-notification § HTML Digest Email Content`, all scenarios + edge cases
- [x] 4.2 Create `src/notifications/email.py`: `send_digest(entries, checks, settings, session) → Notification`; pre-check `Notification` table for `run_date=today, status="sent"` → skip if exists; if `len(relevant)==0` → insert `status="skipped"`, return; render HTML; call Resend SDK; retry on 429 with backoff (1s, 2s, 4s); on persistent failure → insert `status="failed"`, log, return (exit 0); on 401/403 → insert `status="failed"`, log critical, raise (exit 1 via pipeline boundary) — satisfies `digest-notification § Single Digest Per Day`, `§ Skip on No Entries`, `§ Resend Integration` (all 4 scenarios), `§ Audit Trail`

**Verification**: Unit test `tests/test_templates.py` — golden HTML snapshot. Unit test `tests/test_email.py` — mock Resend: success / 429 retry / 401 → raises / already-sent dedup.

---

## Phase 5: Pipeline Orchestration & Entry Point
> **Work Unit 3 / PR 3**

- [ ] 5.1 Create `src/services/monitor.py`: `run_pipeline() → int`; call `check_connection()` (exit 1 on failure); stage 1 `fetch_feeds` → `parse_entries` → `dedup_and_persist`; stage 2 `KeywordFilter.filter` → `GeminiClassifier.classify_batch` → `persist_relevance_checks`; stage 3 `send_digest`; error boundaries per spec table (recoverable vs unrecoverable); collect pipeline metrics; emit structured summary log at end — satisfies `monitor-pipeline § Ordered Stage Execution`, `§ Stage Error Boundaries`, `§ Structured Pipeline Summary Log`
- [ ] 5.2 Create `src/main.py`: `asyncio.run(run_pipeline())`; `sys.exit(exit_code)`; catches top-level uncaught exceptions (exit 1) — satisfies `monitor-pipeline § Env Var Validation at Startup` (delegated to `Settings` init)
- [ ] 5.3 Create `.github/workflows/monitor.yml`: cron `0 8 * * 1-5`, `workflow_dispatch`, `ubuntu-latest`, Python 3.11, `pip install -r requirements.txt`, `python -m src.main`, env secrets block, `timeout-minutes: 10` — satisfies proposal deploy requirement

**Verification**: Integration test `tests/test_monitor.py` — mock all I/O; verify stage order; verify exit 0 on success; verify exit 1 on DB failure; verify exit 0 on Resend failure.

---

## Phase 6: Tests Completion
> **Work Unit 3 / PR 3** (continues)

- [ ] 6.1 Create `tests/__init__.py` and `tests/conftest.py` with shared fixtures: mock `Settings`, in-memory SQLite engine (or mock session), sample RSS XML fixture
- [ ] 6.2 Create `tests/fixtures/sample_feed.xml` — well-formed RSS fixture for parser tests
- [ ] 6.3 Complete `tests/test_parser.py`: well-formed entry → `BocEntry`; missing guid → skipped; malformed `pubDate` → `pub_date=None`; HTML stripped from description — satisfies `boc-feed-ingestion` scenarios
- [ ] 6.4 Complete `tests/test_keywords.py`: keyword match (case-insensitive); no match; empty keyword list; large volume (794 entries < 5s) — satisfies `relevance-filtering § Keyword Pre-Filter`
- [ ] 6.5 Complete `tests/test_classifier.py`: mock `google.genai`; valid JSON relevant; valid JSON not-relevant; malformed JSON → keyword-only; empty `gemini_api_key` → skip AI; quota exhaustion mid-batch → keyword-only for remainder — satisfies `relevance-filtering § Gemini AI Classification` + `§ Quota Exhaustion`
- [ ] 6.6 Complete `tests/test_email.py`: mock Resend SDK; first send → `status="sent"`; duplicate run → skip; no entries → `status="skipped"`; 429 retry → success; 429 exhausted → `status="failed"` exit 0; 401 → exit 1 — satisfies `digest-notification` scenarios
- [ ] 6.7 Complete `tests/test_monitor.py`: full pipeline mock; stage ordering; exit codes per error boundary table — satisfies `monitor-pipeline` scenarios

**Verification**: `pytest tests/ --tb=short` in CI passes with no failures.
