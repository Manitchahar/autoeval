"""Local stdio MCP tools for the current autoeval workspace."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from autoeval.config import load_config
from autoeval.evaluators.runner import run_evals as evaluate_workspace
from autoeval.generator.checks import load_checks
from autoeval.generator.dataset import load_regression_set
from autoeval.harnesses import build_harness
from autoeval.llm import build_llm_client
from autoeval.replay.step_replay import run_step_replay
from autoeval.scanner.discovery import run_scan
from autoeval.store import AutoEvalStore

try:
    from mcp.server import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

mcp = MCPServer("autoeval")


@mcp.tool()
def list_failures() -> list[dict[str, Any]]:
    """List failure modes from the latest scan in the local SQLite database."""
    store = AutoEvalStore()
    return [mode.model_dump(mode="json") for mode in store.list_failure_modes()]


@mcp.tool()
def scan_traces(policy_path: str = "", budget_usd: float = 2.0) -> dict[str, Any]:
    """Scan imported traces for production failures and save the scan summary."""
    if not math.isfinite(budget_usd) or budget_usd < 0:
        raise ValueError("budget_usd must be finite and nonnegative")
    root = Path.cwd()
    cfg = load_config(root)
    policy = policy_path or cfg.policy_path
    policy_text = (root / policy).read_text(encoding="utf-8") if policy else ""
    llm = build_llm_client(cfg.api, demo=cfg.harness.provider == "demo")
    harness = build_harness(cfg.harness.provider, llm, cfg.harness.timeout_seconds)
    summary = run_scan(
        AutoEvalStore(root=root), root=root, policy_text=policy_text, budget_usd=budget_usd,
        harness=harness if budget_usd > 0 and harness.is_available() else None,
        llm_client=llm,
    )
    return summary.model_dump(mode="json")


@mcp.tool()
def run_evals(prod_sample_size: int = 50) -> dict[str, Any]:
    """Evaluate a random production sample and the saved regression set separately."""
    if prod_sample_size < 0:
        raise ValueError("prod_sample_size must be nonnegative")
    root = Path.cwd()
    cfg = load_config(root)
    checks = load_checks(root / "checks.yaml")
    reg_path = root / "regression_set.json"
    regression = load_regression_set(reg_path) if reg_path.is_file() else None
    summary = evaluate_workspace(
        AutoEvalStore(root=root), checks, regression,
        build_llm_client(cfg.api, demo=cfg.harness.provider == "demo"),
        prod_sample_size=prod_sample_size,
    )
    return summary.model_dump(mode="json")


@mcp.tool()
def replay_step(prompt_path: str = "", model: str = "", k_trials: int = 3) -> dict[str, Any]:
    """Replay model decisions and return per-case Fixed, Broke, and Flaky results."""
    root = Path.cwd()
    cfg = load_config(root)
    summary = run_step_replay(
        AutoEvalStore(root=root), load_regression_set(root / "regression_set.json"),
        load_checks(root / "checks.yaml"),
        build_llm_client(cfg.api, demo=cfg.harness.provider == "demo"),
        new_prompt=(root / prompt_path).read_text(encoding="utf-8") if prompt_path else None,
        prompt_source=prompt_path or "original", model=model or None, k_trials=k_trials,
    )
    return summary.model_dump(mode="json")


def run_mcp_server() -> None:
    """Serve the autoeval tools over MCP stdio."""
    mcp.run(transport="stdio")
