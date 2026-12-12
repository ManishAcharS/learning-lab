"""Add document ownership and persistent ingestion job state.

Revision ID: 0005_add_document_ingestion_jobs
Revises: 0004_add_document_chunks
Create Date: 2026-12-12 00:00:01.000000

The ingestion API needs an owner for authorization and durable state for the
asynchronous job. These columns live on the existing ``documents`` table rather
than introducing a separate job system. ``user_id`` is nullable so the
migration can preserve documents created by the previous schema; the upload
endpoint always sets it, and the ingestion endpoint refuses unowned legacy rows.

``ingest_job_id`` is unique so a job identifier cannot be reused. PostgreSQL
and SQLite both permit multiple NULL values in a unique index, so documents
that have never been queued remain unaffected.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0005_add_document_ingestion_jobs"
down_revision: Union[str, Sequence[str], None] = "0004_add_document_chunks"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add ownership and ingestion-state columns to ``documents``."""
    with op.batch_alter_table("documents") as batch_op:
        batch_op.add_column(sa.Column("user_id", sa.Integer(), nullable=True))
        batch_op.add_column(
            sa.Column(
                "ingest_status",
                sa.String(length=20),
                server_default=sa.text("'pending'"),
                nullable=False,
            )
        )
        batch_op.add_column(sa.Column("ingest_error", sa.Text(), nullable=True))
        batch_op.add_column(
            sa.Column("ingest_job_id", sa.String(length=64), nullable=True)
        )
        batch_op.create_foreign_key(
            "fk_documents_user_id_users",
            "users",
            ["user_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch_op.create_index("ix_documents_user_id", ["user_id"])
        batch_op.create_index("ix_documents_ingest_status", ["ingest_status"])
        batch_op.create_index(
            "ix_documents_ingest_job_id",
            ["ingest_job_id"],
            unique=True,
        )


def downgrade() -> None:
    """Remove deployment-specific ingestion state and ownership."""
    with op.batch_alter_table("documents") as batch_op:
        batch_op.drop_index("ix_documents_ingest_job_id")
        batch_op.drop_index("ix_documents_ingest_status")
        batch_op.drop_index("ix_documents_user_id")
        batch_op.drop_constraint(
            "fk_documents_user_id_users",
            type_="foreignkey",
        )
        batch_op.drop_column("ingest_job_id")
        batch_op.drop_column("ingest_error")
        batch_op.drop_column("ingest_status")
        batch_op.drop_column("user_id")
