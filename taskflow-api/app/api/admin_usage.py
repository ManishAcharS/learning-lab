"""Admin-only daily LLM usage and estimated cost aggregates."""

from __future__ import annotations

from datetime import date as date_type
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.llm_call import LlmCall
from deps import (
    ADMIN_REQUIRED_DETAIL,
    DbSession,
    get_current_admin_user,
)
from models import User
from observability import database_error_context, get_logger

logger = get_logger()

router = APIRouter()

CurrentAdmin = Annotated[User, Depends(get_current_admin_user)]

DEFAULT_DAYS = 7
MIN_DAYS = 1
MAX_DAYS = 90
USAGE_DATABASE_ERROR_DETAIL = "Usage statistics are unavailable"


class DailyUsage(BaseModel):
    """One calendar day of aggregated LLM call usage."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "date": "2026-12-24",
                "call_count": 3,
                "prompt_tokens": 1200,
                "completion_tokens": 450,
                "total_tokens": 1650,
                "estimated_cost": 0.0003,
                "currency": "USD",
            }
        }
    )

    date: date_type = Field(
        description="UTC calendar date of the calls.",
        examples=["2026-12-24"],
    )
    call_count: int = Field(
        ge=0,
        description="Number of successful LLM calls recorded that day.",
        examples=[3],
    )
    prompt_tokens: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Sum of provider-reported prompt tokens, or null when no call "
            "that day reported prompt token usage."
        ),
        examples=[1200],
    )
    completion_tokens: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Sum of provider-reported completion tokens, or null when no "
            "call that day reported completion token usage."
        ),
        examples=[450],
    )
    total_tokens: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Sum of provider-reported total tokens, or null when no call "
            "that day reported total token usage."
        ),
        examples=[1650],
    )
    estimated_cost: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Sum of estimated costs for calls with both usage metadata and "
            "configured model pricing; null when unavailable."
        ),
        examples=[0.0003],
    )
    currency: str | None = Field(
        default=None,
        description="Currency of estimated_cost, or null when unavailable.",
        examples=["USD"],
    )


class AdminUsageResponse(BaseModel):
    """Daily usage totals for the requested lookback window."""

    days: int = Field(ge=MIN_DAYS, le=MAX_DAYS)
    daily: list[DailyUsage]


def _decimal_to_float(value: Decimal | float | None) -> float | None:
    if value is None:
        return None
    return float(value)


@router.get(
    "/admin/usage",
    response_model=AdminUsageResponse,
    status_code=status.HTTP_200_OK,
    tags=["Admin"],
    summary="Get daily LLM usage and estimated cost totals",
    description=(
        "Admin-only daily aggregation of successful LLM calls recorded by "
        "/ask for the last N UTC calendar days (including today). Token sums "
        "and estimated cost cover rows with available provider metadata and "
        "configured model pricing; unavailable values are null rather than "
        "invented. Days with no calls are omitted."
    ),
    responses={
        401: {
            "description": "Missing, invalid, expired, or user-less Bearer token.",
        },
        403: {
            "description": "Authenticated user is not an administrator.",
            "content": {
                "application/json": {
                    "example": {"detail": ADMIN_REQUIRED_DETAIL},
                }
            },
        },
        422: {
            "description": "days must be an integer between 1 and 90.",
        },
        500: {
            "description": "The usage aggregation query failed safely.",
        },
    },
)
def get_admin_usage(
    db: DbSession,
    _current_admin: CurrentAdmin,
    days: Annotated[
        int,
        Query(
            ge=MIN_DAYS,
            le=MAX_DAYS,
            description="Number of UTC calendar days to include (1-90).",
        ),
    ] = DEFAULT_DAYS,
) -> AdminUsageResponse:
    """Aggregate LLM calls by UTC date inside the database."""
    today = datetime.now(timezone.utc).date()
    start_date = today - timedelta(days=days - 1)
    start_at = datetime.combine(start_date, time.min, tzinfo=timezone.utc)
    day_expression = func.date(LlmCall.created_at)

    statement = (
        select(
            day_expression.label("day"),
            func.count(LlmCall.id).label("call_count"),
            func.sum(LlmCall.prompt_tokens).label("prompt_tokens"),
            func.sum(LlmCall.completion_tokens).label("completion_tokens"),
            func.sum(LlmCall.total_tokens).label("total_tokens"),
            func.sum(LlmCall.estimated_cost).label("estimated_cost"),
            func.min(LlmCall.currency).label("currency"),
        )
        .where(LlmCall.created_at >= start_at)
        .group_by(day_expression)
        .order_by(day_expression)
    )
    try:
        rows = db.execute(statement).all()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "admin_usage.query_failed %s",
            database_error_context(exc),
            extra={"error_type": type(exc).__name__},
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=USAGE_DATABASE_ERROR_DETAIL,
        ) from None

    daily = [
        DailyUsage(
            date=row.day,
            call_count=int(row.call_count),
            prompt_tokens=(
                int(row.prompt_tokens)
                if row.prompt_tokens is not None
                else None
            ),
            completion_tokens=(
                int(row.completion_tokens)
                if row.completion_tokens is not None
                else None
            ),
            total_tokens=(
                int(row.total_tokens) if row.total_tokens is not None else None
            ),
            estimated_cost=_decimal_to_float(row.estimated_cost),
            currency=row.currency,
        )
        for row in rows
    ]
    return AdminUsageResponse(days=days, daily=daily)
