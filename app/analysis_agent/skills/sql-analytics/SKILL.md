---
name: sql-analytics
description: Schema-first read-only SQL workflow, CTE style, temporal join governance, and Parquet materialization for modeling handoffs.
---

# SQL Analytics Playbook

1. **Discover before querying:** Call `list_tables` and `describe_table` to confirm exact table names, column names, and types. Call `profile_column` when null rates, date ranges, or cardinality affect the query.
2. **Write clean, bounded SQL:**
   - Use readable CTEs (`WITH ... AS (...)`) for multi-step aggregations and joins.
   - Filter explicitly by date range or status when answering business KPI questions.
   - Remember `execute_sql_query` caps LLM previews at `500` rows — aggregate in SQL instead of dumping raw rows.
3. **Respect temporal governance:** `legacy_leads_2020` (2020–2021 CRM) MUST NEVER be joined, cross-referenced, or unioned with 2024–2025 operational tables (`orders`, `order_items`, `customers`, `products`, `marketing_spend`). Deterministic `sqlglot` guardrails will block violations.
4. **Handoff for modeling:** When `stats_agent` needs a joined, filtered, or aggregated feature set, call `materialize_query_to_parquet` so the full untruncated dataset is saved to the sandbox, and return the exact filename, row count, and column list.
5. **Report clearly:** Always include the exact SQL executed inside a SQL code block, note any truncation flag, and summarize key findings accurately.
