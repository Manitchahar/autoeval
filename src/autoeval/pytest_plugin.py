"""Native pytest plugin for AutoEval regression gates."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from autoeval.comparison import Measurement
    from autoeval.sdk import AutoEval


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register AutoEval CLI options without touching unrelated test runs."""
    group = parser.getgroup("autoeval")
    group.addoption(
        "--autoeval-root",
        action="store",
        default=None,
        help="Path to the AutoEval workspace directory (defaults to cwd or tmp_path).",
    )
    group.addoption(
        "--autoeval-trials",
        action="store",
        type=int,
        default=1,
        help="Default number of evaluation trials per case (1-20).",
    )


def _resolve_workspace_root(request: pytest.FixtureRequest) -> Path:
    explicit = request.config.getoption("--autoeval-root")
    if explicit is not None:
        return Path(explicit)
    cwd = Path.cwd()
    if (cwd / ".autoeval").exists() or (cwd / "checks.yaml").exists():
        return cwd
    rootpath = Path(str(request.config.rootpath))
    if (rootpath / ".autoeval").exists() or (rootpath / "checks.yaml").exists():
        return rootpath
    return Path(request.getfixturevalue("tmp_path"))


@pytest.fixture
def autoeval_suite(request: pytest.FixtureRequest) -> AutoEval:
    """Return an AutoEval workspace instance configured from pytest CLI options."""
    from autoeval.sdk import AutoEval

    trials = int(request.config.getoption("--autoeval-trials"))
    if not 1 <= trials <= 20:
        raise pytest.UsageError("--autoeval-trials must be between 1 and 20.")
    root = _resolve_workspace_root(request)
    return AutoEval(root=root, default_trials=trials)


def assert_no_regressions(baseline: Measurement, candidate: Measurement) -> None:
    """Fail with pass^k, McNemar p-value, and per-case details on regression or flake."""
    comp = baseline.compare(candidate)
    summary = comp.summary(limit=len(comp.changes))
    if summary["status"] not in ("regression", "inconclusive"):
        return

    stats = comp.stats
    p_val = float(stats.get("mcnemar_p_value", 1.0))
    header = (
        f"AutoEval {summary['status']} "
        f"(pass^k={stats.get('baseline_pass_pow_k', 0.0):.1%} -> "
        f"{stats.get('candidate_pass_pow_k', 0.0):.1%}, "
        f"pass@k={stats.get('baseline_pass_at_k', 0.0):.1%} -> "
        f"{stats.get('candidate_pass_at_k', 0.0):.1%}, "
        f"McNemar p-value={p_val:.4g})"
    )
    lines = [header]
    if comp.unverified_checks:
        lines.append(f"  unverified_checks: {', '.join(comp.unverified_checks)}")
    for change in comp.changes:
        if change.status in ("broke", "flaky", "inconclusive"):
            lines.append(
                f"  - [{change.status}] case_id={change.case_id} "
                f"check_id={change.check_id} step_index={change.step_index} "
                f"reason={change.reason}"
            )
    raise AssertionError("\n".join(lines))
