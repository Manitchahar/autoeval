"""Concrete read-only CLI, API, and Demo harnesses plus robust JSON extraction."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from autoeval.config import APIConfig
from autoeval.harnesses.base import AgentHarness
from autoeval.llm import DemoLLMClient, LLMClient, OpenAICompatLLMClient

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def _try_parse_dict(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _unwrap_result_envelope(parsed: dict[str, Any]) -> dict[str, Any]:
    """Unwrap CLI JSON wrapper objects like `{"type": "result", "result": "..."}`."""
    inner = parsed.get("result")
    if isinstance(inner, dict):
        return inner
    if isinstance(inner, str) and (
        "type" in parsed
        or "session_id" in parsed
        or "total_cost_usd" in parsed
        or set(parsed.keys()) == {"result"}
    ):
        try:
            return extract_json_from_output(inner)
        except ValueError:
            if "type" in parsed or set(parsed.keys()) == {"result"}:
                raise
    return parsed


def extract_json_from_output(raw: str) -> dict[str, Any]:
    """Extract a JSON dict from raw text, ```json fences, or CLI `result` wrappers."""
    stripped = (raw or "").strip()
    if not stripped:
        raise ValueError("Harness produced empty output.")

    # 1) Direct JSON object
    direct = _try_parse_dict(stripped)
    if direct is not None:
        return _unwrap_result_envelope(direct)

    # 2) Markdown fenced code blocks (```json ... ``` or ``` ... ```)
    for match in _FENCED_JSON_RE.finditer(stripped):
        candidate = match.group(1).strip()
        fenced = _try_parse_dict(candidate)
        if fenced is not None:
            return _unwrap_result_envelope(fenced)

    # 3) First balanced JSON object embedded in prose
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(stripped[idx:])
                if isinstance(obj, dict):
                    return _unwrap_result_envelope(obj)
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not extract JSON object from harness output: {stripped[:200]!r}")


class _CLIHarnessBase:
    """Shared subprocess runner for read-only coding-agent CLI adapters."""

    name: str
    binary: str

    def __init__(self, timeout_seconds: int = 180) -> None:
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        return shutil.which(self.binary) is not None

    def _build_command(self, prompt: str) -> list[str]:
        raise NotImplementedError

    def run_json(self, prompt: str, context_dir: Path | None = None) -> dict[str, Any]:
        resolved = shutil.which(self.binary)
        if not resolved:
            raise FileNotFoundError(f"CLI binary '{self.binary}' not found on PATH.")
        cmd = self._build_command(prompt)
        cmd[0] = resolved
        proc = subprocess.run(
            cmd,
            cwd=str(context_dir) if context_dir else None,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"{self.name} failed (exit {proc.returncode}): {detail}")
        return extract_json_from_output(proc.stdout)


class ClaudeCodeHarness(_CLIHarnessBase):
    """Read-only Claude Code CLI adapter."""

    name = "claude"
    binary = "claude"

    def _build_command(self, prompt: str) -> list[str]:
        return [
            self.binary,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--permission-mode",
            "plan",
        ]


class CodexHarness(_CLIHarnessBase):
    """Read-only OpenAI Codex CLI adapter."""

    name = "codex"
    binary = "codex"

    def _build_command(self, prompt: str) -> list[str]:
        return [
            self.binary,
            "exec",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            prompt,
        ]


class AgyHarness(_CLIHarnessBase):
    """Read-only Antigravity CLI (`agy`) adapter."""

    name = "agy"
    binary = "agy"

    def _build_command(self, prompt: str) -> list[str]:
        return [
            self.binary,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--mode",
            "plan",
            "--disable-slash-commands",
        ]


class CopilotHarness(_CLIHarnessBase):
    """Read-only GitHub Copilot CLI adapter."""

    name = "copilot"
    binary = "copilot"

    def _build_command(self, prompt: str) -> list[str]:
        return [
            self.binary,
            "-p",
            prompt,
        ]


class APIHarness:
    """Direct OpenAI-compatible LLM API harness."""

    name = "api"

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def is_available(self) -> bool:
        return self.llm_client is not None

    def run_json(self, prompt: str, context_dir: Path | None = None) -> dict[str, Any]:
        resp = self.llm_client.chat(
            [
                {"role": "system", "content": "Respond with a single valid JSON object only."},
                {"role": "user", "content": prompt},
            ],
            response_json=True,
        )
        return extract_json_from_output(resp.content)


class DemoHarness:
    """Zero-key offline demo harness backed by `DemoLLMClient`."""

    name = "demo"

    def __init__(self, llm_client: DemoLLMClient | None = None) -> None:
        self.llm_client = llm_client or DemoLLMClient()

    def is_available(self) -> bool:
        return True

    def run_json(self, prompt: str, context_dir: Path | None = None) -> dict[str, Any]:
        low = prompt.lower()
        if any(k in low for k in ("disagreements", "rewrite", "calibrat")):
            sys_prompt = "Rewrite and calibrate the rubric. Respond with valid JSON only."
        elif any(k in low for k in ("discover", "failure", "policy violation", "scan")):
            sys_prompt = "Discover failure modes and policy violations. Respond with valid JSON only."
        elif any(k in low for k in ("judge", "rubric", '"passed"')):
            sys_prompt = "Judge this trace against the rubric. Respond with valid JSON only."
        else:
            sys_prompt = "Respond with a single valid JSON object only."

        resp = self.llm_client.chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": prompt},
            ],
            response_json=True,
        )
        return extract_json_from_output(resp.content)


def detect_available_harnesses() -> list[dict[str, Any]]:
    """Probe local PATH for supported coding-agent CLIs plus API and Demo backends."""
    cli_specs = [
        ("claude", "claude"),
        ("codex", "codex"),
        ("agy", "agy"),
        ("copilot", "copilot"),
    ]
    results: list[dict[str, Any]] = []
    for name, binary in cli_specs:
        path = shutil.which(binary)
        results.append(
            {
                "name": name,
                "available": path is not None,
                "binary": path,
                "mode": "cli_readonly",
            }
        )

    api_key_present = bool(os.environ.get(APIConfig().api_key_env, ""))
    results.append(
        {
            "name": "api",
            "available": api_key_present,
            "binary": None,
            "mode": "http_api",
        }
    )
    results.append(
        {
            "name": "demo",
            "available": True,
            "binary": None,
            "mode": "offline",
        }
    )
    return results


def build_harness(
    provider: str,
    llm_client: LLMClient | None = None,
    timeout_seconds: int = 180,
) -> AgentHarness:
    """Instantiate an AgentHarness for the given provider name."""
    key = provider.strip().lower()
    if key == "claude":
        return ClaudeCodeHarness(timeout_seconds=timeout_seconds)
    if key == "codex":
        return CodexHarness(timeout_seconds=timeout_seconds)
    if key == "agy":
        return AgyHarness(timeout_seconds=timeout_seconds)
    if key == "copilot":
        return CopilotHarness(timeout_seconds=timeout_seconds)
    if key == "api":
        client = llm_client or OpenAICompatLLMClient(APIConfig())
        return APIHarness(client)
    if key == "demo":
        demo_client = llm_client if isinstance(llm_client, DemoLLMClient) else DemoLLMClient()
        return DemoHarness(demo_client)
    raise ValueError(f"Unsupported harness provider: {provider!r}")
