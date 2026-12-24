"""Add LLM call usage tracking and admin user flag.

Revision ID: 0007_add_llm_calls
Revises: 0006_add_conversation_memory
Create Date: 2026-12-24 00:00:00.000000

Token counts and estimated cost are nullable so missing provider usage or
unconfigured model pricing is represented as NULL instead of fabricated data.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0007_add_llm_calls"
down_revision: Union[str, Sequence[str], None] = "0006_add_conversation_memory"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create ``llm_calls`` and add the ``users.is_admin`` flag."""
    with op.batch_alter_table("users") as batch_op:
        batch_op.add_column(
            sa.Column(
                "is_admin",
                sa.Boolean(),
                server_default=sa.text("false"),
                nullable=False,
            )
        )

    op.create_table(
        "llm_calls",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("model_name", sa.String(length=120), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column("total_tokens", sa.Integer(), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("estimated_cost", sa.Numeric(18, 10), nullable=True),
        sa.Column("currency", sa.String(length=16), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "prompt_tokens IS NULL OR prompt_tokens >= 0",
            name="ck_llm_calls_prompt_tokens_non_negative",
        ),
        sa.CheckConstraint(
            "completion_tokens IS NULL OR completion_tokens >= 0",
            name="ck_llm_calls_completion_tokens_non_negative",
        ),
        sa.CheckConstraint(
            "total_tokens IS NULL OR total_tokens >= 0",
            name="ck_llm_calls_total_tokens_non_negative",
        ),
        sa.CheckConstraint(
            "latency_ms >= 0",
            name="ck_llm_calls_latency_non_negative",
        ),
        sa.CheckConstraint(
            "estimated_cost IS NULL OR estimated_cost >= 0",
            name="ck_llm_calls_estimated_cost_non_negative",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sqlite_autoincrement=True,
    )
    op.create_index(
        "ix_llm_calls_user_id",
        "llm_calls",
        ["user_id"],
        unique=False,
    )
    op.create_index(
        "ix_llm_calls_created_at",
        "llm_calls",
        ["created_at"],
        unique=False,
    )


def downgrade() -> None:
    """Drop only the LLM usage table and admin flag."""
    op.drop_index("ix_llm_calls_created_at", table_name="llm_calls")
    op.drop_index("ix_llm_calls_user_id", table_name="llm_calls")
    op.drop_table("llm_calls")
    with op.batch_alter_table("users") as batch_op:
        batch_op.drop_column("is_admin")
