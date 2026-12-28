"""Per-user daily request usage counters for quota enforcement."""

from __future__ import annotations

from datetime import date

from sqlalchemy import (
    CheckConstraint,
    Date,
    ForeignKey,
    Index,
    Integer,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from database import Base


class UsageCounter(Base):
    """One authenticated user's usage count for one calendar day.

    ``usage_date`` is the UTC calendar date when the request was admitted.
    The unique ``(user_id, usage_date)`` constraint gives the database an
    atomic row to upsert and increment, so concurrent requests cannot exceed
    the configured daily limit.
    """

    __tablename__ = "usage_counters"
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "usage_date",
            name="uq_usage_counters_user_date",
        ),
        Index("ix_usage_counters_user_id", "user_id"),
        CheckConstraint(
            "request_count >= 0",
            name="ck_usage_counters_request_count_non_negative",
        ),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    usage_date: Mapped[date] = mapped_column(Date, nullable=False)
    request_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )
