"""Record OpenAI Agents SDK tool calls in Sovara traces.

Call ``instrument()`` once at startup, after importing ``agents``. Function tools are recorded as
tool steps; agent tools open a child trace. A run that finishes inside a turn sets the turn's
output to its final output. Model calls are recorded by ``sovara.auto_instrument()`` through the
HTTP client.
"""

from __future__ import annotations

__all__ = ["instrument"]


def instrument() -> None:
    """Record OpenAI Agents tools and turn outputs inside Sovara traces; idempotent."""
    from sovara_openai_agents._patch import openai_agents_patch

    openai_agents_patch()
