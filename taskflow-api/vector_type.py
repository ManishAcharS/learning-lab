"""SQLAlchemy type for the PostgreSQL pgvector ``vector`` column type.

The application must keep working with SQLite for local development and tests,
where pgvector is unavailable. :class:`Vector` therefore renders as
``vector(dimensions)`` on PostgreSQL and as JSON on every other dialect. The
ingestion code and ORM models can share one column definition while only
PostgreSQL relies on pgvector.

No similarity-search operators are implemented yet; this type covers storage,
bind, and result conversion only.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.types import JSON, TypeDecorator, UserDefinedType


class PGVector(UserDefinedType):
    """Minimal PostgreSQL ``vector(n)`` type backed by pgvector."""

    cache_ok = True

    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions

    def get_col_spec(self, **kw: Any) -> str:
        return f"vector({self.dimensions})"

    def bind_processor(self, dialect):
        def process(value):
            if value is None:
                return None
            if isinstance(value, str):
                return value
            return "[" + ",".join(format(float(item), ".17g") for item in value) + "]"

        return process

    def result_processor(self, dialect, coltype):
        def process(value):
            if value is None or isinstance(value, (list, tuple)):
                return None if value is None else list(value)
            if isinstance(value, str):
                inner = value.strip()
                if inner.startswith("[") and inner.endswith("]"):
                    inner = inner[1:-1]
                if not inner:
                    return []
                return [float(part) for part in inner.split(",")]
            return value

        return process


class Vector(TypeDecorator):
    """Portable vector column: pgvector on PostgreSQL, JSON elsewhere."""

    impl = JSON
    cache_ok = True

    def __init__(self, dimensions: int) -> None:
        if isinstance(dimensions, bool) or not isinstance(dimensions, int):
            raise ValueError("vector dimensions must be an integer")
        if dimensions <= 0:
            raise ValueError("vector dimensions must be positive")
        self.dimensions = dimensions
        super().__init__()

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(PGVector(self.dimensions))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if dialect.name == "postgresql":
            if isinstance(value, str):
                return value
            return "[" + ",".join(format(float(item), ".17g") for item in value) + "]"
        return [float(item) for item in value]

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if isinstance(value, str):
            inner = value.strip()
            if inner.startswith("[") and inner.endswith("]"):
                inner = inner[1:-1]
            if not inner:
                return []
            return [float(part) for part in inner.split(",")]
        return [float(item) for item in value]
