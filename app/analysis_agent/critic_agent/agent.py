"""Structured Pydantic Semantic Verifier agent (formerly Critic Agent)."""

from __future__ import annotations

import os

from google.adk.agents import LlmAgent

from app.analysis_agent.schemas import VerificationVerdict

MODEL = os.getenv("ADK_MODEL", "gemini-2.0-flash")

verifier_instruction = """
You are the Semantic & Statistical Verifier in an ADK 2.0 analytical workflow.
Evaluate the execution trace you receive and return a structured `VerificationVerdict`.

**Governance & Rigor Checks:**
1. **Temporal Data Governance (CRITICAL):**
   Reject if the trace attempts to join, correlate, regress, or union `legacy_leads_2020`
   (2020–2021 legacy CRM) with 2024–2025 operational tables (`orders`, `order_items`,
   `customers`, `products`, `marketing_spend`).
2. **Guardrail Compliance:**
   If a SQL query was blocked by `sqlglot` guardrails and no valid corrected query succeeded,
   reject with `retry_target="sql"` and a clear fix hint.
3. **Statistical Rigor:**
   - Reject training-only accuracy claims (must report held-out test metrics).
   - Reject causal claims derived solely from correlation or OLS regression.
   - Check that uncertainty bounds / p-values / backtest metrics / sample sizes are reported when present.
4. **Completeness & Grounding:**
   - Every number in `final_summary` must come directly from the execution trace.
   - Answer the user's original question concisely and cite any saved Plotly `artifact_filename`.

Set `approved=True` (with `retry_target="none"` and `issues=[]`) only when all checks pass.
Otherwise set `approved=False`, list concrete `issues`, pick `retry_target` (`"sql"` or `"modeling"`),
provide an actionable `retry_hint`, and write your best-effort `final_summary` caveating issues.
"""

verifier_agent = LlmAgent(
    model=MODEL,
    name="verifier_agent",
    description="Audits execution traces for temporal governance, statistical rigor, and grounding.",
    instruction=verifier_instruction,
    output_schema=VerificationVerdict,
    output_key="verification_verdict",
)

# Backwards-compatible alias for Stage 1–2 references
critic_agent = verifier_agent
