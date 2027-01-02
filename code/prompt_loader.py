"""Versioned Jinja2 prompt template loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

PROMPTS_DIR = Path(__file__).parent / "prompts"
PROMPT_VERSION = "v1"

_ENV = Environment(
    loader=FileSystemLoader(str(PROMPTS_DIR)),
    undefined=StrictUndefined,
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
)


def render_system_prompt(version: str = PROMPT_VERSION) -> str:
    """Render static system prompt (no dynamic variables for prefix caching)."""
    return _ENV.get_template(f"system_{version}.j2").render()


def render_case_user_prompt(req: Any, version: str = PROMPT_VERSION) -> str:
    return _ENV.get_template(f"case_user_{version}.j2").render(req=req)


def render_repair_prompt(errors: list[str], version: str = PROMPT_VERSION) -> str:
    return _ENV.get_template(f"repair_{version}.j2").render(errors=errors)
