"""Add LLM call usage tracking and admin user flag.

Revision ID: 0007_add_llm_calls
Revises: 0006_add_conversation_memory
Create Date: 2026-12-24 00:00:00.000000

Token counts and estimated cost are nullable so missing provider usage or
unconfigured model pricing is represented as NULL instead of fabricated data.

An earlier application startup could create ``llm_calls`` through SQLAlchemy's
``create_all`` without recording this revision. In online mode, an existing
table is therefore inspected first. It is reused only when its complete schema
matches this migration; otherwise the upgrade aborts before making changes.
Offline SQL generation keeps the normal unconditional DDL output.
"""

import re
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0007_add_llm_calls"
down_revision: Union[str, Sequence[str], None] = "0006_add_conversation_memory"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


class MigrationSchemaError(RuntimeError):
    """Raised when an existing schema cannot be safely reconciled."""


_EXPECTED_COLUMN_TYPES = {
    "postgresql": {
        "id": "integer",
        "user_id": "integer",
        "model_name": "varchar(120)",
        "prompt_tokens": "integer",
        "completion_tokens": "integer",
        "total_tokens": "integer",
        "latency_ms": "integer",
        "estimated_cost": "numeric(18,10)",
        "currency": "varchar(16)",
        "created_at": "timestampwithtimezone",
    },
    "sqlite": {
        "id": "integer",
        "user_id": "integer",
        "model_name": "varchar(120)",
        "prompt_tokens": "integer",
        "completion_tokens": "integer",
        "total_tokens": "integer",
        "latency_ms": "integer",
        "estimated_cost": "numeric(18,10)",
        "currency": "varchar(16)",
        "created_at": "datetime",
    },
}

_EXPECTED_COLUMN_NULLABILITY = {
    "id": False,
    "user_id": False,
    "model_name": False,
    "prompt_tokens": True,
    "completion_tokens": True,
    "total_tokens": True,
    "latency_ms": False,
    "estimated_cost": True,
    "currency": True,
    "created_at": False,
}

_EXPECTED_CHECKS = {
    "ck_llm_calls_prompt_tokens_non_negative": (
        "prompt_tokens IS NULL OR prompt_tokens >= 0"
    ),
    "ck_llm_calls_completion_tokens_non_negative": (
        "completion_tokens IS NULL OR completion_tokens >= 0"
    ),
    "ck_llm_calls_total_tokens_non_negative": (
        "total_tokens IS NULL OR total_tokens >= 0"
    ),
    "ck_llm_calls_latency_non_negative": "latency_ms >= 0",
    "ck_llm_calls_estimated_cost_non_negative": (
        "estimated_cost IS NULL OR estimated_cost >= 0"
    ),
}

_EXPECTED_INDEXES = {
    "ix_llm_calls_user_id": ("user_id",),
    "ix_llm_calls_created_at": ("created_at",),
}


def _normalize_type(type_name: str) -> str:
    return re.sub(r"\s+", "", str(type_name).strip().lower()).replace(
        "charactervarying", "varchar"
    )


def _compact_sql(value: str) -> str:
    return re.sub(r"\s+", "", str(value).strip().lower())


def _normalize_check_sql(value: str) -> str:
    compact = _compact_sql(value)
    if compact.startswith("check"):
        compact = compact[len("check"):]
    compact = compact.replace("::numeric", "").replace("::integer", "")
    return compact.replace("(", "").replace(")", "")


def _normalize_default(value: object) -> str | None:
    if value is None:
        return None
    normalized = " ".join(str(value).strip().lower().split())
    if normalized in {"now()", "current_timestamp"}:
        return "current_timestamp"
    return normalized


def _normalize_boolean_default(value: object) -> str | None:
    normalized = _normalize_default(value)
    if normalized is None:
        return None
    normalized = normalized.replace("::boolean", "").strip("() ")
    if normalized in {"false", "'false'", "0"}:
        return "false"
    if normalized in {"true", "'true'", "1"}:
        return "true"
    return normalized


def _compare_columns(dialect_name: str, actual_columns: dict) -> list[str]:
    problems: list[str] = []
    expected_types = _EXPECTED_COLUMN_TYPES[dialect_name]
    missing = sorted(set(expected_types) - set(actual_columns))
    extra = sorted(set(actual_columns) - set(expected_types))
    if missing:
        problems.append(
            "llm_calls is missing columns: " + ", ".join(missing)
        )
    if extra:
        problems.append(
            "llm_calls has unexpected columns: " + ", ".join(extra)
        )

    for name, expected_type in expected_types.items():
        actual = actual_columns.get(name)
        if actual is None:
            continue
        actual_type = _normalize_type(actual["type"])
        if actual_type != expected_type:
            problems.append(
                f"llm_calls.{name} has type {actual_type!r}, "
                f"expected {expected_type!r}"
            )
        expected_nullable = _EXPECTED_COLUMN_NULLABILITY[name]
        if bool(actual["nullable"]) is not expected_nullable:
            problems.append(
                f"llm_calls.{name} nullable={actual['nullable']!r}, "
                f"expected {expected_nullable!r}"
            )

        raw_default = actual["default"]
        if name == "id":
            if dialect_name == "postgresql":
                default = _normalize_default(raw_default)
                if default is None or not re.fullmatch(
                    r"nextval\('(?:[^']*\.)?llm_calls_id_seq'::regclass\)",
                    default,
                ):
                    problems.append(
                        "llm_calls.id default must reference "
                        f"llm_calls_id_seq; found {raw_default!r}"
                    )
            elif raw_default is not None:
                problems.append(
                    "llm_calls.id must not have a SQLite default; "
                    f"found {raw_default!r}"
                )
        elif name == "created_at":
            if _normalize_default(raw_default) != "current_timestamp":
                problems.append(
                    "llm_calls.created_at default must be CURRENT_TIMESTAMP "
                    f"or now(); found {raw_default!r}"
                )
        elif raw_default is not None:
            problems.append(
                f"llm_calls.{name} must not have a default; "
                f"found {raw_default!r}"
            )
    return problems


def _compare_checks(actual_checks: dict[str, str]) -> list[str]:
    problems: list[str] = []
    missing = sorted(set(_EXPECTED_CHECKS) - set(actual_checks))
    extra = sorted(set(actual_checks) - set(_EXPECTED_CHECKS))
    if missing:
        problems.append(
            "llm_calls is missing check constraints: " + ", ".join(missing)
        )
    if extra:
        problems.append(
            "llm_calls has unexpected check constraints: " + ", ".join(extra)
        )
    for name, expected_expression in _EXPECTED_CHECKS.items():
        actual_expression = actual_checks.get(name)
        if actual_expression is None:
            continue
        if _normalize_check_sql(actual_expression) != _normalize_check_sql(
            expected_expression
        ):
            problems.append(
                f"llm_calls check constraint {name} has definition "
                f"{actual_expression!r}"
            )
    return problems


def _compare_indexes(actual_indexes: dict[str, dict]) -> list[str]:
    problems: list[str] = []
    missing = sorted(set(_EXPECTED_INDEXES) - set(actual_indexes))
    extra = sorted(set(actual_indexes) - set(_EXPECTED_INDEXES))
    if missing:
        problems.append("llm_calls is missing indexes: " + ", ".join(missing))
    if extra:
        problems.append("llm_calls has unexpected indexes: " + ", ".join(extra))
    for name, expected_columns in _EXPECTED_INDEXES.items():
        actual = actual_indexes.get(name)
        if actual is None:
            continue
        columns = tuple(actual.get("columns") or ())
        if columns != expected_columns:
            problems.append(
                f"index {name} covers {columns!r}, expected {expected_columns!r}"
            )
        if bool(actual.get("unique")):
            problems.append(f"index {name} must not be unique")
        if bool(actual.get("partial")) or bool(actual.get("expression")):
            problems.append(f"index {name} must be a simple column index")
    return problems


def _verify_postgres_llm_calls(bind) -> list[str]:
    problems: list[str] = []
    column_rows = bind.execute(
        sa.text(
            """
            SELECT a.attname,
                   pg_catalog.format_type(a.atttypid, a.atttypmod) AS data_type,
                   a.attnotnull,
                   pg_get_expr(ad.adbin, ad.adrelid) AS default_expr
            FROM pg_attribute AS a
            LEFT JOIN pg_attrdef AS ad
              ON ad.adrelid = a.attrelid AND ad.adnum = a.attnum
            WHERE a.attrelid = to_regclass('llm_calls')
              AND a.attnum > 0
              AND NOT a.attisdropped
            ORDER BY a.attnum
            """
        )
    ).mappings().all()
    actual_columns = {
        row["attname"]: {
            "type": row["data_type"],
            "nullable": not row["attnotnull"],
            "default": row["default_expr"],
        }
        for row in column_rows
    }
    problems.extend(_compare_columns("postgresql", actual_columns))

    sequence_rows = bind.execute(
        sa.text(
            """
            SELECT seq_ns.nspname AS sequence_schema,
                   seq.relname AS sequence_name,
                   table_ns.nspname AS table_schema,
                   tbl.relname AS table_name,
                   attr.attname AS column_name
            FROM pg_class AS seq
            JOIN pg_namespace AS seq_ns
              ON seq_ns.oid = seq.relnamespace
            JOIN pg_depend AS dep
              ON dep.objid = seq.oid
             AND dep.classid = 'pg_class'::regclass
            JOIN pg_class AS tbl
              ON tbl.oid = dep.refobjid
            JOIN pg_namespace AS table_ns
              ON table_ns.oid = tbl.relnamespace
            JOIN pg_attribute AS attr
              ON attr.attrelid = tbl.oid
             AND attr.attnum = dep.refobjsubid
            WHERE seq.relkind = 'S'
              AND dep.deptype IN ('a', 'i')
              AND tbl.oid = to_regclass('llm_calls')
              AND attr.attname = 'id'
            """
        )
    ).mappings().all()
    if len(sequence_rows) != 1:
        problems.append(
            "llm_calls.id must own exactly one sequence; "
            f"found {len(sequence_rows)}"
        )
    else:
        sequence = sequence_rows[0]
        if (
            sequence["sequence_name"] != "llm_calls_id_seq"
            or sequence["table_name"] != "llm_calls"
            or sequence["column_name"] != "id"
            or sequence["sequence_schema"] != sequence["table_schema"]
        ):
            problems.append(
                "llm_calls.id sequence ownership does not match "
                "llm_calls_id_seq -> llm_calls.id"
            )

    constraint_rows = bind.execute(
        sa.text(
            """
            SELECT conname, contype, pg_get_constraintdef(oid) AS definition
            FROM pg_constraint
            WHERE conrelid = to_regclass('llm_calls')
            """
        )
    ).mappings().all()
    primary_keys = [
        row for row in constraint_rows if row["contype"] == "p"
    ]
    foreign_keys = [
        row for row in constraint_rows if row["contype"] == "f"
    ]
    check_constraints = {
        row["conname"]: row["definition"]
        for row in constraint_rows
        if row["contype"] == "c"
    }
    unexpected_constraints = [
        row
        for row in constraint_rows
        if row["contype"] not in {"p", "f", "c"}
    ]
    if (
        len(primary_keys) != 1
        or primary_keys[0]["conname"] != "llm_calls_pkey"
        or _compact_sql(primary_keys[0]["definition"]) != "primarykey(id)"
    ):
        problems.append(
            "llm_calls primary key must be llm_calls_pkey on (id)"
        )
    if (
        len(foreign_keys) != 1
        or foreign_keys[0]["conname"] != "llm_calls_user_id_fkey"
        or _compact_sql(foreign_keys[0]["definition"]).replace(
            "public.", ""
        )
        != "foreignkey(user_id)referencesusers(id)ondeletecascade"
    ):
        problems.append(
            "llm_calls foreign key must be llm_calls_user_id_fkey "
            "user_id -> users.id ON DELETE CASCADE"
        )
    problems.extend(_compare_checks(check_constraints))
    for row in unexpected_constraints:
        problems.append(
            f"llm_calls has unexpected constraint {row['conname']} "
            f"({row['contype']})"
        )

    index_rows = bind.execute(
        sa.text(
            """
            SELECT idx.relname AS index_name,
                   i.indisunique AS is_unique,
                   i.indisprimary AS is_primary,
                   i.indpred IS NOT NULL AS is_partial,
                   i.indexprs IS NOT NULL AS is_expression,
                   COALESCE(
                       array_agg(attr.attname ORDER BY key_cols.ordinality)
                           FILTER (WHERE attr.attname IS NOT NULL),
                       ARRAY[]::text[]
                   ) AS columns
            FROM pg_index AS i
            JOIN pg_class AS idx ON idx.oid = i.indexrelid
            LEFT JOIN LATERAL unnest(i.indkey)
                WITH ORDINALITY AS key_cols(attnum, ordinality) ON TRUE
            LEFT JOIN pg_attribute AS attr
              ON attr.attrelid = i.indrelid
             AND attr.attnum = key_cols.attnum
            WHERE i.indrelid = to_regclass('llm_calls')
            GROUP BY idx.relname, i.indisunique, i.indisprimary,
                     i.indpred, i.indexprs, i.indexrelid
            ORDER BY idx.relname
            """
        )
    ).mappings().all()
    actual_indexes = {
        row["index_name"]: {
            "columns": tuple(row["columns"] or ()),
            "unique": bool(row["is_unique"]),
            "partial": bool(row["is_partial"]),
            "expression": bool(row["is_expression"]),
        }
        for row in index_rows
        if not row["is_primary"]
    }
    problems.extend(_compare_indexes(actual_indexes))
    return problems


def _verify_sqlite_llm_calls(bind) -> list[str]:
    inspector = sa.inspect(bind)
    problems: list[str] = []
    actual_columns = {
        column["name"]: {
            "type": str(column["type"]),
            "nullable": bool(column["nullable"]),
            "default": column["default"],
        }
        for column in inspector.get_columns("llm_calls")
    }
    problems.extend(_compare_columns("sqlite", actual_columns))

    primary_key = inspector.get_pk_constraint("llm_calls")
    if list(primary_key.get("constrained_columns") or ()) != ["id"]:
        problems.append("llm_calls primary key must cover (id) only")

    foreign_keys = inspector.get_foreign_keys("llm_calls")
    if len(foreign_keys) != 1:
        problems.append(
            "llm_calls must have exactly one foreign key; "
            f"found {len(foreign_keys)}"
        )
    else:
        foreign_key = foreign_keys[0]
        options = {
            str(key).lower(): str(value).upper()
            for key, value in (foreign_key.get("options") or {}).items()
        }
        if (
            list(foreign_key.get("constrained_columns") or ()) != ["user_id"]
            or foreign_key.get("referred_table") != "users"
            or list(foreign_key.get("referred_columns") or ()) != ["id"]
            or options.get("ondelete") != "CASCADE"
        ):
            problems.append(
                "llm_calls foreign key must be "
                "user_id -> users.id ON DELETE CASCADE"
            )

    actual_checks = {
        check["name"]: check["sqltext"]
        for check in inspector.get_check_constraints("llm_calls")
    }
    problems.extend(_compare_checks(actual_checks))

    actual_indexes = {
        index["name"]: {
            "columns": tuple(index.get("column_names") or ()),
            "unique": bool(index.get("unique")),
        }
        for index in inspector.get_indexes("llm_calls")
    }
    problems.extend(_compare_indexes(actual_indexes))

    unique_constraints = inspector.get_unique_constraints("llm_calls")
    if unique_constraints:
        names = ", ".join(
            str(constraint.get("name")) for constraint in unique_constraints
        )
        problems.append(
            "llm_calls has unexpected unique constraints: " + names
        )

    table_sql = bind.execute(
        sa.text(
            "SELECT sql FROM sqlite_master "
            "WHERE type = 'table' AND name = 'llm_calls'"
        )
    ).scalar()
    if table_sql is None or "AUTOINCREMENT" not in table_sql.upper():
        problems.append(
            "llm_calls must use SQLite AUTOINCREMENT on its primary key"
        )
    return problems


def _verify_existing_llm_calls(bind) -> list[str]:
    dialect_name = bind.dialect.name
    if dialect_name == "postgresql":
        return _verify_postgres_llm_calls(bind)
    if dialect_name == "sqlite":
        return _verify_sqlite_llm_calls(bind)
    return [
        f"cannot verify existing llm_calls table on dialect {dialect_name!r}"
    ]


def _inspect_is_admin(bind) -> tuple[bool, list[str]]:
    dialect_name = bind.dialect.name
    if dialect_name == "postgresql":
        row = bind.execute(
            sa.text(
                """
                SELECT pg_catalog.format_type(a.atttypid, a.atttypmod)
                           AS data_type,
                       a.attnotnull,
                       pg_get_expr(ad.adbin, ad.adrelid) AS default_expr
                FROM pg_attribute AS a
                LEFT JOIN pg_attrdef AS ad
                  ON ad.adrelid = a.attrelid AND ad.adnum = a.attnum
                WHERE a.attrelid = to_regclass('users')
                  AND a.attname = 'is_admin'
                  AND a.attnum > 0
                  AND NOT a.attisdropped
                """
            )
        ).mappings().first()
        if row is None:
            return False, []
        problems: list[str] = []
        if _normalize_type(row["data_type"]) != "boolean":
            problems.append(
                "users.is_admin must have type boolean; "
                f"found {row['data_type']!r}"
            )
        if not row["attnotnull"]:
            problems.append("users.is_admin must be NOT NULL")
        if (
            _normalize_boolean_default(row["default_expr"])
            != "false"
        ):
            problems.append(
                "users.is_admin must default to false; "
                f"found {row['default_expr']!r}"
            )
        return True, problems

    if dialect_name == "sqlite":
        columns = {
            column["name"]: column
            for column in sa.inspect(bind).get_columns("users")
        }
        column = columns.get("is_admin")
        if column is None:
            return False, []
        problems = []
        if _normalize_type(str(column["type"])) != "boolean":
            problems.append(
                "users.is_admin must have type BOOLEAN; "
                f"found {column['type']!r}"
            )
        if column["nullable"]:
            problems.append("users.is_admin must be NOT NULL")
        if _normalize_boolean_default(column["default"]) != "false":
            problems.append(
                "users.is_admin must default to false; "
                f"found {column['default']!r}"
            )
        return True, problems

    raise MigrationSchemaError(
        f"Cannot inspect users.is_admin on unsupported dialect {dialect_name!r}"
    )


def _abort_on_drift(problems: list[str]) -> None:
    if not problems:
        return
    details = "\n".join(f" - {problem}" for problem in problems)
    raise MigrationSchemaError(
        "Schema drift detected while reconciling migration 0007; "
        "no tables, columns, indexes, or data were changed:\n"
        f"{details}"
    )


def _add_is_admin_column() -> None:
    with op.batch_alter_table("users") as batch_op:
        batch_op.add_column(
            sa.Column(
                "is_admin",
                sa.Boolean(),
                server_default=sa.text("false"),
                nullable=False,
            )
        )


def _create_llm_calls() -> None:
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


def upgrade() -> None:
    """Create ``llm_calls`` and add ``users.is_admin`` safely."""
    if op.get_context().as_sql:
        _add_is_admin_column()
        _create_llm_calls()
        return

    bind = op.get_bind()
    table_names = set(sa.inspect(bind).get_table_names())
    llm_calls_exists = "llm_calls" in table_names

    problems: list[str] = []
    if llm_calls_exists:
        problems.extend(_verify_existing_llm_calls(bind))
    is_admin_exists, is_admin_problems = _inspect_is_admin(bind)
    problems.extend(is_admin_problems)
    _abort_on_drift(problems)

    if not is_admin_exists:
        _add_is_admin_column()
    if not llm_calls_exists:
        _create_llm_calls()


def downgrade() -> None:
    """Drop only the LLM usage table and admin flag."""
    op.drop_index("ix_llm_calls_created_at", table_name="llm_calls")
    op.drop_index("ix_llm_calls_user_id", table_name="llm_calls")
    op.drop_table("llm_calls")
    with op.batch_alter_table("users") as batch_op:
        batch_op.drop_column("is_admin")
