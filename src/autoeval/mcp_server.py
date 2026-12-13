"""Local stdio MCP tools for the current autoeval workspace."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from autoeval import AutoEval, suite_lock
from autoeval.agent_cli import validation_summary
from autoeval.compact import replay_summary, run_summary, scan_summary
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


def _local(path: str) -> Path:
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(Path.cwd().resolve()) or not resolved.is_file():
        raise ValueError("Select an existing file inside the workspace.")
    return resolved


@mcp.tool()
def import_traces(path: str) -> dict:
    """Import workspace JSONL into the local store. Never import candidate outputs here."""
    ev = AutoEval()
    if (ev.root / suite_lock.LOCK_NAME).exists():
        raise ValueError("Use a separate workspace for new traces after freezing.")
    return ev.import_traces(_local(path)).model_dump(mode="json")


@mcp.tool()
def discover(policy_path: str = "", budget_usd: float = 0, max_cases: int = 50) -> dict:
    """Generate and test a new suite from imported data. Zero budget keeps discovery offline."""
    ev = AutoEval()
    ev.discover(
        _local(policy_path) if policy_path else None, budget_usd=budget_usd, max_cases=max_cases
    )
    return validation_summary(ev)


@mcp.tool()
def validate_suite() -> dict:
    """Challenge each evaluator and flag inconclusive evidence."""
    return validation_summary(AutoEval())


@mcp.tool()
def baseline(save: str) -> dict:
    """Record original regressions under a new immutable run name."""
    return AutoEval().run(save=save).summary()


@mcp.tool()
def candidate_inputs(offset: int = 0, limit: int = 5) -> list[dict]:
    """Page through redacted input histories, excluding final answers and reference labels."""
    return AutoEval().inputs(offset, min(limit, 20))


@mcp.tool()
def evaluate_candidate(path: str, save: str) -> dict:
    """Score one JSONL output per trace. The baseline stays untouched."""
    return AutoEval().evaluate(_local(path), save=save).summary()


@mcp.tool()
def compare(baseline: str, candidate: str) -> dict:
    """Pair cases and checks and show newly broken checks first."""
    ev = AutoEval()
    return ev.load(baseline).compare(ev.load(candidate)).summary()


@mcp.tool()
def explain_case(run: str, case_id: str) -> list[dict]:
    """Read check evidence from a saved baseline or candidate for a single case."""
    return [o.model_dump() for o in AutoEval().load(run).observations if o.case_id == case_id]


@mcp.tool()
def list_failures(offset: int = 0, limit: int = 10) -> list[dict[str, Any]]:
    """List ranked failure modes with example IDs; page to get more."""
    if offset < 0 or not 1 <= limit <= 50:
        raise ValueError("Use offset >= 0 and limit 1..50.")
    modes = AutoEvalStore().list_failure_modes()
    return [
        {
            "mode_id": m.mode_id,
            "name": m.name[:160],
            "severity": m.severity,
            "trace_count": len(m.trace_ids),
            "examples": m.trace_ids[:3],
        }
        for m in modes[offset : offset + limit]
    ]


@mcp.tool()
def scan_traces(policy_path: str = "", budget_usd: float = 2.0) -> dict[str, Any]:
    """Scan imported traces for production failures and save the scan summary."""
    if not math.isfinite(budget_usd) or budget_usd < 0:
        raise ValueError("budget_usd must be finite and nonnegative")
    root = Path.cwd()
    cfg = load_config(root)
    policy = _local(policy_path) if policy_path else cfg.policy_path
    policy_text = (root / policy).read_text(encoding="utf-8") if policy else ""
    llm = build_llm_client(
        cfg.api, demo=cfg.harness.provider == "demo" and AutoEvalStore(root=root).is_demo()
    )
    if cfg.harness.provider == "demo" and not AutoEvalStore(root=root).is_demo():
        budget_usd = 0
    harness = build_harness(cfg.harness.provider, llm, cfg.harness.timeout_seconds)
    summary = run_scan(
        AutoEvalStore(root=root),
        root=root,
        policy_text=policy_text,
        budget_usd=budget_usd,
        harness=harness if budget_usd > 0 and harness.is_available() else None,
        llm_client=llm,
    )
    return scan_summary(summary)


@mcp.tool()
def run_evals(prod_sample_size: int = 50) -> dict[str, Any]:
    """Evaluate a random production sample and the saved regression set separately."""
    if prod_sample_size < 0:
        raise ValueError("prod_sample_size must be nonnegative")
    root = Path.cwd()
    cfg = load_config(root)
    if (root / suite_lock.LOCK_NAME).exists():
        AutoEval(root)._suite()
    checks = load_checks(root / "checks.yaml")
    reg_path = root / "regression_set.json"
    regression = load_regression_set(reg_path) if reg_path.is_file() else None
    summary = evaluate_workspace(
        AutoEvalStore(root=root),
        checks,
        regression,
        build_llm_client(
            cfg.api, demo=cfg.harness.provider == "demo" and AutoEvalStore(root=root).is_demo()
        ),
        prod_sample_size=prod_sample_size,
    )
    return run_summary(summary)


@mcp.tool()
def replay_step(prompt_path: str = "", model: str = "", k_trials: int = 3) -> dict[str, Any]:
    """Replay model decisions and return per-case Fixed, Broke, and Flaky results."""
    root = Path.cwd()
    cfg = load_config(root)
    if not 1 <= k_trials <= 20:
        raise ValueError("Use 1 to 20 trials.")
    if (root / suite_lock.LOCK_NAME).exists():
        AutoEval(root)._suite()
    summary = run_step_replay(
        AutoEvalStore(root=root),
        load_regression_set(root / "regression_set.json"),
        load_checks(root / "checks.yaml"),
        build_llm_client(
            cfg.api, demo=cfg.harness.provider == "demo" and AutoEvalStore(root=root).is_demo()
        ),
        new_prompt=_local(prompt_path).read_text(encoding="utf-8") if prompt_path else None,
        prompt_source=prompt_path or "original",
        model=model or None,
        k_trials=k_trials,
    )
    return replay_summary(summary)


def run_mcp_server() -> None:
    """Serve the autoeval tools over MCP stdio."""
    mcp.run(transport="stdio")
