"""Loader for progressive-disclosure ADK 2.0 SkillToolset playbooks."""

from __future__ import annotations

from pathlib import Path

from google.adk.skills import load_skill_from_dir
from google.adk.tools.skill_toolset import SkillToolset

SKILLS_DIR = Path(__file__).resolve().parent / "skills"


def load_skills(names: list[str] | None = None) -> list:
    """Load ADK skill directories containing SKILL.md manifests."""
    if not SKILLS_DIR.is_dir():
        return []

    if names is None:
        dirs = sorted(
            p for p in SKILLS_DIR.iterdir() if p.is_dir() and (p / "SKILL.md").is_file()
        )
    else:
        dirs = []
        for name in names:
            skill_dir = SKILLS_DIR / name
            if not (skill_dir / "SKILL.md").is_file():
                raise FileNotFoundError(f"Skill '{name}' not found at {skill_dir}")
            dirs.append(skill_dir)

    return [load_skill_from_dir(d) for d in dirs]


def build_skill_toolset(names: list[str]) -> SkillToolset:
    """Build a lazy-loading SkillToolset for the requested skill names."""
    return SkillToolset(skills=load_skills(names))
