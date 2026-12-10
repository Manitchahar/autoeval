"""Freeze the eval suite (checks + regression set) behind content hashes.

A frozen suite cannot drift silently between the run that justified it and the
CI gate that relies on it: ``autoeval run --frozen`` refuses to score a suite
whose files no longer match ``suite.lock``.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from autoeval.models import utc_now

LOCK_NAME = "suite.lock"
SUITE_FILES = ("checks.yaml", "regression_set.json")
# Below this many cases a single flipped case moves the pass rate by >5 points.
SMALL_SUITE_CASES = 20
# Warn when one failure mode accounts for more than this share of failure cases.
DOMINANT_MODE_SHARE = 0.4


def _file_hash(path: Path) -> str:
    # Normalize line endings so a git checkout with autocrlf hashes the same.
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def suite_hashes(base: Path) -> dict[str, str]:
    return {name: _file_hash(base / name) for name in SUITE_FILES if (base / name).exists()}


def suite_warnings(base: Path) -> list[str]:
    """Measurement-quality warnings worth reading before freezing."""
    reg_path = base / "regression_set.json"
    if not reg_path.exists():
        return ["regression_set.json is missing; only the prod sample will be scored."]
    cases = json.loads(reg_path.read_text(encoding="utf-8-sig")).get("cases", [])
    warnings: list[str] = []
    if len(cases) < SMALL_SUITE_CASES:
        warnings.append(
            f"Only {len(cases)} regression cases: one flipped case moves the pass rate by "
            f"{100 / max(len(cases), 1):.0f} points."
        )
    failure_modes = Counter(
        mid for case in cases if case.get("bucket") == "failure" for mid in case.get("failure_mode_ids", [])
    )
    n_failure = sum(case.get("bucket") == "failure" for case in cases)
    if n_failure and failure_modes:
        mode, count = failure_modes.most_common(1)[0]
        if count / n_failure > DOMINANT_MODE_SHARE:
            warnings.append(
                f"Failure mode {mode!r} covers {count}/{n_failure} failure cases; "
                "regenerate with a lower --max-per-mode so it cannot dominate the score."
            )
    return warnings


def write_lock(base: Path) -> dict[str, Any]:
    hashes = suite_hashes(base)
    if "checks.yaml" not in hashes:
        raise FileNotFoundError("checks.yaml not found; run `autoeval generate` first.")
    lock = {"version": 1, "frozen_at": utc_now().isoformat(), "files": hashes}
    (base / LOCK_NAME).write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return lock


def verify_lock(base: Path) -> list[str]:
    """Return problems with the frozen suite; an empty list means it matches."""
    lock_path = base / LOCK_NAME
    if not lock_path.exists():
        return [f"{LOCK_NAME} not found; run `autoeval freeze` first."]
    try:
        frozen = json.loads(lock_path.read_text(encoding="utf-8-sig")).get("files", {})
    except (ValueError, AttributeError):
        return [f"{LOCK_NAME} is not valid JSON."]
    current = suite_hashes(base)
    problems = []
    for name in sorted(set(frozen) | set(current)):
        if name not in current:
            problems.append(f"{name} was frozen but is now missing.")
        elif name not in frozen:
            problems.append(f"{name} exists but was not part of the frozen suite.")
        elif frozen[name] != current[name]:
            problems.append(f"{name} changed since it was frozen.")
    return problems
