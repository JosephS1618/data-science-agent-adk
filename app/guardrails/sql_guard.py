"""Deterministic SQL AST validation using sqlglot."""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

RestrictedJoinGroup = tuple[frozenset[str], frozenset[str], str]

DEFAULT_RESTRICTED_JOIN_GROUPS: tuple[RestrictedJoinGroup, ...] = (
    (
        frozenset({"legacy_leads_2020"}),
        frozenset({"orders", "order_items", "customers", "products", "marketing_spend"}),
        (
            "Temporal governance violation: `legacy_leads_2020` (2020-2021 legacy CRM) cannot be "
            "joined, cross-referenced, or unioned with 2025 operational warehouse tables."
        ),
    ),
)

FORBIDDEN_FUNCTIONS = frozenset(
    {
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_text",
        "glob",
        "parquet_scan",
        "sqlite_attach",
        "postgres_attach",
        "http_get",
        "copy",
    }
)

_FORBIDDEN_TYPE_NAMES = (
    "Drop",
    "Delete",
    "Insert",
    "Update",
    "Create",
    "Alter",
    "Command",
    "Copy",
    "Attach",
    "Detach",
    "Pragma",
    "Merge",
    "Grant",
    "Revoke",
)

FORBIDDEN_STATEMENT_TYPES = tuple(
    cls for name in _FORBIDDEN_TYPE_NAMES if (cls := getattr(exp, name, None)) is not None
)


@dataclass(frozen=True)
class SqlValidationResult:
    """Result of deterministic SQL AST validation."""

    allowed: bool
    reason: str | None
    tables_referenced: list[str]
    normalized_sql: str | None


def _function_name(node: exp.Expression) -> str:
    if isinstance(node, exp.Anonymous):
        return (node.name or "").lower()
    if isinstance(node, exp.Func):
        sql_name = node.sql_name()
        if sql_name:
            return sql_name.lower()
        return (node.name or "").lower()
    return ""


def validate_sql(
    query: str,
    schema_map: dict[str, set[str]] | None = None,
    restricted_join_groups: tuple[RestrictedJoinGroup, ...] | None = None,
) -> SqlValidationResult:
    """Validate SQL AST for read-only safety, schema validity, and join governance."""
    if not query or not query.strip():
        return SqlValidationResult(
            allowed=False,
            reason="SQL query must not be empty.",
            tables_referenced=[],
            normalized_sql=None,
        )

    try:
        parsed = sqlglot.parse(query, read="duckdb")
    except ParseError as exc:
        return SqlValidationResult(
            allowed=False,
            reason=f"SQL syntax error: {exc}",
            tables_referenced=[],
            normalized_sql=None,
        )

    statements = [stmt for stmt in parsed if stmt is not None]
    if len(statements) != 1:
        return SqlValidationResult(
            allowed=False,
            reason=(
                f"Multi-statement SQL is not allowed (found {len(statements)} statements). "
                "Submit exactly one SELECT/WITH statement."
            ),
            tables_referenced=[],
            normalized_sql=None,
        )

    stmt = statements[0]

    # Reject DDL/DML/command nodes anywhere in the AST
    for node in stmt.walk():
        if FORBIDDEN_STATEMENT_TYPES and isinstance(node, FORBIDDEN_STATEMENT_TYPES):
            return SqlValidationResult(
                allowed=False,
                reason=(
                    f"Forbidden SQL operation '{type(node).__name__}'. "
                    "Only read-only SELECT/WITH queries are allowed."
                ),
                tables_referenced=[],
                normalized_sql=None,
            )

    if not isinstance(stmt, (exp.Select, exp.SetOperation)):
        return SqlValidationResult(
            allowed=False,
            reason=(
                f"Unsupported SQL statement type '{type(stmt).__name__}'. "
                "Only read-only SELECT/WITH queries are permitted."
            ),
            tables_referenced=[],
            normalized_sql=None,
        )

    # Reject external file/network IO functions
    for node in stmt.walk():
        if isinstance(node, (exp.Func, exp.Anonymous)):
            fname = _function_name(node)
            if fname in FORBIDDEN_FUNCTIONS:
                return SqlValidationResult(
                    allowed=False,
                    reason=(
                        f"Forbidden external I/O function '{fname}'. "
                        "Query registered warehouse tables directly."
                    ),
                    tables_referenced=[],
                    normalized_sql=None,
                )

    cte_names = {cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE) if cte.alias_or_name}

    base_tables: set[str] = set()
    alias_to_table: dict[str, str] = {}
    for table in stmt.find_all(exp.Table):
        raw_name = (table.name or "").lower()
        if not raw_name or raw_name in cte_names:
            continue
        base_tables.add(raw_name)
        alias_to_table[raw_name] = raw_name
        alias = (table.alias or "").lower()
        if alias:
            alias_to_table[alias] = raw_name

    sorted_tables = sorted(base_tables)

    # Validate tables and qualified columns against live warehouse schema
    if schema_map is not None:
        normalized_schema = {
            tbl.lower(): {col.lower() for col in cols} for tbl, cols in schema_map.items()
        }
        unknown_tables = [tbl for tbl in sorted_tables if tbl not in normalized_schema]
        if unknown_tables:
            return SqlValidationResult(
                allowed=False,
                reason=(
                    f"Unknown table(s): {unknown_tables}. "
                    f"Available tables: {sorted(normalized_schema)}"
                ),
                tables_referenced=sorted_tables,
                normalized_sql=None,
            )

        for col in stmt.find_all(exp.Column):
            qualifier = (col.table or "").lower()
            col_name = (col.name or "").lower()
            if not qualifier or not col_name:
                continue
            target_table = alias_to_table.get(qualifier)
            if target_table and target_table in normalized_schema:
                valid_cols = normalized_schema[target_table]
                if col_name not in valid_cols:
                    return SqlValidationResult(
                        allowed=False,
                        reason=(
                            f"Unknown column '{col.name}' on table '{target_table}'. "
                            f"Valid columns: {sorted(valid_cols)}"
                        ),
                        tables_referenced=sorted_tables,
                        normalized_sql=None,
                    )

    # Enforce semantic/temporal join governance rules
    groups = (
        DEFAULT_RESTRICTED_JOIN_GROUPS
        if restricted_join_groups is None
        else restricted_join_groups
    )
    for group_a, group_b, message in groups:
        if (base_tables & group_a) and (base_tables & group_b):
            return SqlValidationResult(
                allowed=False,
                reason=message,
                tables_referenced=sorted_tables,
                normalized_sql=None,
            )

    return SqlValidationResult(
        allowed=True,
        reason=None,
        tables_referenced=sorted_tables,
        normalized_sql=stmt.sql(dialect="duckdb"),
    )
