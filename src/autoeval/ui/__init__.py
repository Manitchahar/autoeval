"""Static, self-contained web UI assets for autoeval (no build step, no CDN)."""

from __future__ import annotations

from pathlib import Path

UI_DIR = Path(__file__).resolve().parent


def asset_path(name: str) -> Path:
    """Absolute path to a bundled UI asset (e.g. ``calibrate.html``)."""
    return UI_DIR / name


def read_asset(name: str) -> str:
    return asset_path(name).read_text(encoding="utf-8")
