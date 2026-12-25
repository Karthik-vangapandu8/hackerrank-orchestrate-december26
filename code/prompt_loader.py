"""Jinja2 prompt template loader for versioned, modular prompts."""

from pathlib import Path
from jinja2 import Environment, FileSystemLoader


_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_ENV = Environment(
    loader=FileSystemLoader(_PROMPTS_DIR),
    trim_blocks=True,
    lstrip_blocks=True,
)


def render_prompt(template_name: str, **kwargs: object) -> str:
    return _ENV.get_template(template_name).render(**kwargs)
