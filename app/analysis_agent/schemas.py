"""Typed Pydantic schemas for ADK 2.0 graph workflow routing and verification."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AnalysisPlan(BaseModel):
    """Structured routing decision emitted by planner_agent."""

    route: Literal["sql_only", "modeling_only", "sql_then_modeling"] = Field(
        description="Which specialist workflow branch should execute."
    )
    reasoning: str = Field(description="Brief rationale for selecting this route.")
    sql_task: str = Field(
        default="",
        description="Concrete SQL discovery/query/materialization instruction if SQL is needed.",
    )
    modeling_task: str = Field(
        default="",
        description="Concrete statistical modeling and visualization goal if modeling is needed.",
    )
    target_tables: list[str] = Field(
        default_factory=list,
        description="Relevant warehouse tables to inspect or model.",
    )


class VerificationVerdict(BaseModel):
    """Structured governance and rigor verdict emitted by verifier_agent."""

    approved: bool = Field(
        description="True only if governance, rigor, and completeness checks all pass."
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Specific issues found when rejected (empty when approved).",
    )
    retry_target: Literal["none", "sql", "modeling"] = Field(
        default="none",
        description="Which specialist node should retry when approved is False.",
    )
    retry_hint: str = Field(
        default="",
        description="Actionable instructions to fix the rejected output on retry.",
    )
    final_summary: str = Field(
        description="Clear, user-facing markdown answer grounded strictly in verified tool outputs."
    )
