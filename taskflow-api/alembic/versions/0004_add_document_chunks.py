"""Add pgvector-backed document ingestion tables.

Revision ID: 0004_add_document_chunks
Revises: 0003_add_comments_table
Create Date: 2026-12-12 00:00:00.000000

The configured Gemini embedding model (``gemini-embedding-001``) returns
3072-dimensional vectors by default. The ``embedding`` column therefore uses
``vector(3072)`` on PostgreSQL.

pgvector limits HNSW/IVFFlat indexes on ``vector`` to 2000 dimensions. To keep
the full 3072-dimensional embedding while still indexing it, the migration adds
an HNSW expression index over ``embedding::halfvec(3072)``. HNSW is chosen over
IVFFlat because it needs no training or list tuning and works on a small or
growing corpus. Cosine distance matches the normalized Gemini embeddings.

SQLite has no pgvector support, so the portable ORM type renders the embedding
column as JSON there. The SQLite branch creates the same logical tables without
the extension or vector index, keeping local tests independent of PostgreSQL.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from embedding_config import EMBEDDING_DIMENSIONS
from vector_type import Vector

# revision identifiers, used by Alembic.
revision: str = "0004_add_document_chunks"
down_revision: Union[str, Sequence[str], None] = "0003_add_comments_table"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

HNSW_INDEX_NAME = "ix_document_chunks_embedding_hnsw"


def upgrade() -> None:
    """Enable pgvector, create ingestion tables, and add the vector index."""
    dialect_name = op.get_context().dialect.name
    is_postgres = dialect_name == "postgresql"

    if is_postgres:
        # pgvector is a PostgreSQL extension. The migration is idempotent for
        # databases where an operator already enabled it.
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "documents",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_documents_content_hash",
        "documents",
        ["content_hash"],
        unique=False,
    )

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("document_id", sa.String(length=64), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column(
            "embedding",
            Vector(EMBEDDING_DIMENSIONS),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "chunk_index >= 0",
            name="ck_document_chunks_index_non_negative",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_document_chunks_document_chunk",
        ),
        sqlite_autoincrement=True,
    )
    op.create_index(
        "ix_document_chunks_document_id",
        "document_chunks",
        ["document_id"],
        unique=False,
    )

    if is_postgres:
        # ``vector`` indexes cap at 2000 dimensions; the halfvec expression
        # keeps the full vector while making it indexable (halfvec supports
        # 4000 dimensions).
        op.execute(
            f"""
            CREATE INDEX {HNSW_INDEX_NAME}
            ON document_chunks
            USING hnsw ((embedding::halfvec({EMBEDDING_DIMENSIONS})) halfvec_cosine_ops)
            WITH (m = 16, ef_construction = 64)
            """
        )


def downgrade() -> None:
    """Remove the ingestion tables and vector index.

    The pgvector extension is intentionally left installed. Extensions are
    database-level shared resources and dropping one could break other
    consumers; the upgraded schema only requires that it exist when the tables
    are recreated.
    """
    dialect_name = op.get_context().dialect.name

    if dialect_name == "postgresql":
        op.execute(f"DROP INDEX IF EXISTS {HNSW_INDEX_NAME}")

    op.drop_index(
        "ix_document_chunks_document_id",
        table_name="document_chunks",
    )
    op.drop_table("document_chunks")
    op.drop_index("ix_documents_content_hash", table_name="documents")
    op.drop_table("documents")
