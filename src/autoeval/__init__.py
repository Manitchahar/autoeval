"""autoeval — Local-first, observability-agnostic auto-eval engine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from autoeval.sdk import AutoEval

__all__ = ["AutoEval"]
__version__ = "0.2.0"


def __getattr__(name: str) -> Any:
    # pytest loads this package in every project that has it installed (see pytest_plugin),
    # so the engine is imported on first use only.
    if name == "AutoEval":
        from autoeval.sdk import AutoEval

        globals()[name] = AutoEval
        return AutoEval
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
