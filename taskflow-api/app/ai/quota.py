"""Per-user daily quota for authenticated ``POST /ask`` requests.

Policy
------
* Each authenticated user may make **50** ``POST /ask`` requests per calendar
  day. The day boundary is midnight **UTC**; the counter row is keyed by
  ``(user_id, usage_date)`` and ``reset_at`` is always the next midnight UTC.
* The quota is consumed when a request passes authentication, request
  validation, and input guardrails and is admitted for processing, before any
  retrieval or LLM call. A request that later fails (including an LLM timeout,
  provider error, or missing conversation) therefore still consumes one unit.
  Rejected validation/authentication/guardrail requests do not consume quota.
* Incrementing uses an atomic database upsert with a ``request_count < limit``
  predicate and commits immediately, so concurrent requests cannot exceed the
  limit and a failed LLM call cannot roll the counter back.

The separate 10-requests-per-minute burst limit is enforced by the shared
SlowAPI limiter in :mod:`rate_limit`, before this function runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from app.models.usage_counter import UsageCounter

DAILY_ASK_LIMIT = 50
QUOTA_TIMEZONE = timezone.utc
QUOTA_TIMEZONE_NAME = "UTC"
DAILY_QUOTA_EXCEEDED_DETAIL = "Daily ask quota exceeded"


@dataclass(frozen=True, slots=True)
class QuotaDecision:
    """Result of attempting to consume one daily quota unit."""

    allowed: bool
    limit: int
    used: int
    reset_at: datetime


def utc_now() -> datetime:
    """Return the current timezone-aware UTC time.

    Tests replace this function with a frozen clock for date-boundary checks.
    """
    return datetime.now(timezone.utc)


def _normalized_now() -> datetime:
    now = utc_now()
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def quota_date_and_reset(
    now: datetime | None = None,
) -> tuple[date, datetime]:
    """Return the UTC usage date and the next UTC midnight for ``now``."""
    current = _normalized_now() if now is None else now
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    usage_date = current.date()
    reset_at = datetime.combine(
        usage_date + timedelta(days=1),
        time.min,
        tzinfo=QUOTA_TIMEZONE,
    )
    return usage_date, reset_at


def _increment_counter(
    db: Session,
    *,
    user_id: int,
    usage_date: date,
    limit: int,
) -> int | None:
    """Atomically insert-or-increment one counter row.

    Returns the new count when the request fits within ``limit`` and ``None``
    when the row is already at the limit. The conditional update and the
    unique ``(user_id, usage_date)`` constraint make the check-and-increment a
    single database operation.
    """
    dialect_name = db.get_bind().dialect.name
    if dialect_name == "postgresql":
        insert_factory = pg_insert
    elif dialect_name == "sqlite":
        insert_factory = sqlite_insert
    else:  # pragma: no cover - this app supports SQLite and PostgreSQL only
        raise RuntimeError(f"Unsupported database dialect: {dialect_name}")

    statement = insert_factory(UsageCounter).values(
        user_id=user_id,
        usage_date=usage_date,
        request_count=1,
    )
    statement = statement.on_conflict_do_update(
        index_elements=["user_id", "usage_date"],
        set_={"request_count": UsageCounter.request_count + 1},
        where=UsageCounter.request_count < limit,
    ).returning(UsageCounter.request_count)
    return db.execute(statement).scalar_one_or_none()


def consume_daily_quota(
    db: Session,
    *,
    user_id: int,
    limit: int = DAILY_ASK_LIMIT,
) -> QuotaDecision:
    """Attempt to consume one daily request unit for ``user_id``.

    The counter change is committed immediately. Callers must run this after
    authentication (and request/input validation) and before expensive work.
    """
    usage_date, reset_at = quota_date_and_reset()

    # End any read-only transaction started while authenticating the request so
    # SQLite does not need to upgrade a stale snapshot to a write transaction.
    db.commit()

    new_count = _increment_counter(
        db,
        user_id=user_id,
        usage_date=usage_date,
        limit=limit,
    )
    if new_count is not None:
        db.commit()
        return QuotaDecision(
            allowed=True,
            limit=limit,
            used=new_count,
            reset_at=reset_at,
        )

    current_count = db.scalar(
        select(UsageCounter.request_count).where(
            UsageCounter.user_id == user_id,
            UsageCounter.usage_date == usage_date,
        )
    )
    db.rollback()
    return QuotaDecision(
        allowed=False,
        limit=limit,
        used=current_count if current_count is not None else limit,
        reset_at=reset_at,
    )


def daily_quota_exceeded_content(decision: QuotaDecision) -> dict[str, object]:
    """Build the stable 429 JSON body for an exhausted daily quota."""
    return {
        "detail": DAILY_QUOTA_EXCEEDED_DETAIL,
        "limit": decision.limit,
        "used": decision.used,
        "reset_at": decision.reset_at.isoformat(),
    }
