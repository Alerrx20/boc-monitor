"""Database engine, session factory, and utility helpers.

Uses SQLAlchemy 2.0 async API with asyncpg driver.  Designed for a Neon
PostgreSQL free-tier endpoint where cold-start reconnects can take ~500 ms —
``pool_pre_ping=True`` handles stale connections transparently.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.config import Settings
from src.models.db import Base

logger = logging.getLogger(__name__)

# Module-level singletons (initialised by ``setup_database``)
_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def setup_database(settings: Settings) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create and cache the async engine and session factory.

    Safe to call multiple times — returns cached instances after first call.

    Parameters
    ----------
    settings:
        Application settings that supply the ``database_url`` and pool config.

    Returns
    -------
    tuple[AsyncEngine, async_sessionmaker[AsyncSession]]
        The engine and session factory singletons.
    """
    global _engine, _session_factory

    if _engine is not None and _session_factory is not None:
        return _engine, _session_factory

    _engine = create_async_engine(
        settings.database_url,
        echo=False,
        pool_pre_ping=True,
        pool_size=settings.db_pool_size,
        pool_timeout=30,
        pool_recycle=300,  # recycle connections every 5 min (Neon idle timeout)
    )

    _session_factory = async_sessionmaker(
        bind=_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
        autocommit=False,
    )

    logger.debug(
        "Database engine created",
        extra={"pool_size": settings.db_pool_size, "pool_timeout": 30},
    )
    return _engine, _session_factory


async def init_db(settings: Settings) -> None:
    """Create all tables if they don't exist yet (idempotent).

    Uses ``metadata.create_all()`` — suitable for greenfield deploys.
    For production schema migrations consider Alembic.

    Parameters
    ----------
    settings:
        Used to initialise the engine when not already set up.
    """
    engine, _ = setup_database(settings)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    logger.info("Database schema verified / created")


async def check_connection(settings: Settings, retries: int = 3, delay: float = 5.0) -> None:
    """Verify the database is reachable, retrying on transient failures.

    Parameters
    ----------
    settings:
        Used to initialise the engine when not already set up.
    retries:
        Number of attempts before raising the last exception (default: 3).
    delay:
        Seconds to wait between retry attempts (default: 5).

    Raises
    ------
    Exception
        The last connection error after all retries are exhausted.
    """
    engine, _ = setup_database(settings)
    last_exc: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            async with engine.connect() as conn:
                await conn.execute(__import__("sqlalchemy").text("SELECT 1"))
            logger.info("Database connection OK", extra={"attempt": attempt})
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.warning(
                "Database connection failed",
                extra={"attempt": attempt, "retries": retries, "error": str(exc)},
            )
            if attempt < retries:
                await asyncio.sleep(delay)

    logger.error(
        "Database unreachable after %d attempts", retries, extra={"error": str(last_exc)}
    )
    raise last_exc  # type: ignore[misc]


@asynccontextmanager
async def get_session(settings: Settings) -> AsyncGenerator[AsyncSession, None]:
    """Async context manager that yields a database session.

    Commits on clean exit, rolls back on exception.

    Parameters
    ----------
    settings:
        Used to initialise the session factory when not already set up.

    Yields
    ------
    AsyncSession
        An open SQLAlchemy async session.
    """
    _, factory = setup_database(settings)

    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def close_engine() -> None:
    """Dispose the engine and clear module-level singletons.

    Call this at the end of the pipeline run to cleanly close all pooled
    connections — important in a short-lived cron process.
    """
    global _engine, _session_factory

    if _engine is not None:
        await _engine.dispose()
        logger.debug("Database engine disposed")
        _engine = None
        _session_factory = None
