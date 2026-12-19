"""Entrypoint exposing the ADK 2.0 Graph Workflow for `adk web` and runners."""

from google.adk.apps import App

from .workflow import build_analysis_workflow

root_agent = build_analysis_workflow()
app = App(name="analysis_agent", root_agent=root_agent)
