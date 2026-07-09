"""SQLAlchemy 2.0 async ORM models for BOC Monitor.

Tables
------
boc_entries        – one row per BOC publication entry (dedup by guid)
relevance_checks   – AI / keyword classification result per entry
notifications      – email digest audit trail (one row per pipeline run)
"""

from __future__ import annotations

import datetime as dt

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""


class BocEntry(Base):
    """A single BOC publication entry ingested from an RSS feed.

    ``guid`` is the CVE code assigned by the BOC and serves as the
    globally-unique dedup key across all 4 section feeds.
    """

    __tablename__ = "boc_entries"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    guid: Mapped[str] = mapped_column(String(512), nullable=False, unique=True, index=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    link: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    section: Mapped[str] = mapped_column(String(128), nullable=False)
    department: Mapped[str | None] = mapped_column(Text, nullable=True)
    pub_date: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    # Relationships
    relevance_checks: Mapped[list[RelevanceCheck]] = relationship(
        "RelevanceCheck",
        back_populates="entry",
        cascade="all, delete-orphan",
        lazy="select",
    )

    def __repr__(self) -> str:
        return f"<BocEntry id={self.id} guid={self.guid!r} section={self.section!r}>"


class RelevanceCheck(Base):
    """Classification result for a ``BocEntry``.

    One row is created per entry that passes the keyword pre-filter.
    ``method`` records whether Gemini AI or the keyword fallback was used.
    """

    __tablename__ = "relevance_checks"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    entry_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("boc_entries.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    is_relevant: Mapped[bool] = mapped_column(Boolean, nullable=False)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    category: Mapped[str | None] = mapped_column(String(128), nullable=True)
    method: Mapped[str] = mapped_column(
        String(32), nullable=False, default="ai"
    )  # "ai" | "keyword-only"
    ai_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    checked_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    # Relationship
    entry: Mapped[BocEntry] = relationship("BocEntry", back_populates="relevance_checks")

    def __repr__(self) -> str:
        return (
            f"<RelevanceCheck id={self.id} entry_id={self.entry_id} "
            f"relevant={self.is_relevant} method={self.method!r}>"
        )


class Notification(Base):
    """Email digest audit trail.

    One row per calendar date.  ``digest_date`` has a unique constraint so
    the idempotency guard in ``send_digest`` can rely on a DB-level check.
    """

    __tablename__ = "notifications"
    __table_args__ = (UniqueConstraint("digest_date", name="uq_notifications_digest_date"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    sent_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    entry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    resend_id: Mapped[str | None] = mapped_column(String(256), nullable=True)
    digest_date: Mapped[dt.date] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending"
    )  # "sent" | "skipped" | "failed" | "pending"
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    def __repr__(self) -> str:
        return (
            f"<Notification id={self.id} date={self.digest_date} "
            f"status={self.status!r} entries={self.entry_count}>"
        )
