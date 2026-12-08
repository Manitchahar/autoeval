"""Agent harness protocol for read-only coding-agent CLIs and direct LLM backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol


class AgentHarness(Protocol):
    """Protocol implemented by all read-only agent CLI and API harnesses."""

    name: str

    def is_available(self) -> bool: ...

    def run_json(self, prompt: str, context_dir: Path | None = None) -> dict[str, Any]: ...
