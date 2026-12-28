"""Add per-user daily usage counters for the /ask quota.

Revision ID: 0008_add_usage_counters
Revises: 0007_add_llm_calls
Create Date: 2026-12-28 00:00:00.000000

The unique ``(user_id, usage_date)`` constraint supports the atomic upsert
used to enforce the daily quota. Dates are UTC calendar dates.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0008_add_usage_counters"
down_revision: Union[str, Sequence[str], None] = "0007_add_llm_calls"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create ``usage_counters`` and its indexes."""
    op.create_table(
        "usage_counters",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("usage_date", sa.Date(), nullable=False),
        sa.Column(
            "request_count",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "request_count >= 0",
            name="ck_usage_counters_request_count_non_negative",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "user_id",
            "usage_date",
            name="uq_usage_counters_user_date",
        ),
        sqlite_autoincrement=True,
    )
    op.create_index(
        "ix_usage_counters_user_id",
        "usage_counters",
        ["user_id"],
        unique=False,
    )


def downgrade() -> None:
    """Drop only the daily usage-counter table and its index."""
    op.drop_index("ix_usage_counters_user_id", table_name="usage_counters")
    op.drop_table("usage_counters")
