"""Workspace configuration for autoeval (.autoeval/config.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class HarnessConfig(BaseModel):
    """Coding-agent harness or API backend used for scan / generate / calibrate."""

    provider: Literal["claude", "codex", "agy", "copilot", "api", "demo"] = "demo"
    model: str | None = None
    timeout_seconds: int = 180


class APIConfig(BaseModel):
    """Direct LLM API settings for fast parallel judging (`run`) and exact `replay --step`."""

    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_concurrency: int = 8


class LangfuseConfig(BaseModel):
    """Langfuse v5 connection settings (secrets read from env by default)."""

    host: str = "https://cloud.langfuse.com"
    public_key_env: str = "LANGFUSE_PUBLIC_KEY"
    secret_key_env: str = "LANGFUSE_SECRET_KEY"


class RedactionConfig(BaseModel):
    """Zero-dependency regex PII redaction settings."""

    enabled: bool = True
    custom_patterns: dict[str, str] = Field(default_factory=dict)


class AutoEvalConfig(BaseModel):
    """Root project config saved in `.autoeval/config.yaml`."""

    version: int = 1
    policy_path: str | None = None
    harness: HarnessConfig = Field(default_factory=HarnessConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    langfuse: LangfuseConfig = Field(default_factory=LangfuseConfig)
    redaction: RedactionConfig = Field(default_factory=RedactionConfig)


def workspace_dir(root: Path | None = None) -> Path:
    base = (root or Path.cwd()).resolve()
    d = base / ".autoeval"
    d.mkdir(parents=True, exist_ok=True)
    return d


def db_path(root: Path | None = None) -> Path:
    return workspace_dir(root) / "autoeval.db"


def config_path(root: Path | None = None) -> Path:
    return workspace_dir(root) / "config.yaml"


def reports_dir(root: Path | None = None) -> Path:
    d = workspace_dir(root) / "reports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_config(root: Path | None = None) -> AutoEvalConfig:
    path = config_path(root)
    if not path.exists():
        return AutoEvalConfig()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AutoEvalConfig.model_validate(raw)


def save_config(cfg: AutoEvalConfig, root: Path | None = None) -> Path:
    path = config_path(root)
    path.write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    return path
