"""Sealed Held-Out, per-mode caps, and frozen suites (EvalResearchBench lessons)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from typer.testing import CliRunner

from autoeval import suite_lock
from autoeval.calibration.labels import (
    check_pins,
    load_split_state,
    record_split_use,
    split_tune_held_out,
)
from autoeval.cli import app
from autoeval.generator.dataset import build_regression_set
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    FailureMode,
    HumanLabel,
    Message,
    TraceLineage,
)


def _label(trace_id: str, verdict: str, offset: int = 0) -> HumanLabel:
    return HumanLabel(
        label_id=f"{trace_id}-{offset}", trace_id=trace_id, check_id="judge", verdict=verdict,
        created_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=offset),
    )


def _labels(n: int, start: int = 0) -> list[HumanLabel]:
    return [_label(f"t{i}", "fail" if i % 3 == 0 else "pass", i) for i in range(start, start + n)]


def test_pinned_traces_never_cross_the_split(tmp_path: Path) -> None:
    state_path = tmp_path / "calibration_splits.json"
    first = _labels(20)
    tune, held = split_tune_held_out(first)
    assert record_split_use(state_path, "judge", tune, held) == 1

    grown = first + _labels(25, start=20)
    pins = check_pins(load_split_state(state_path), "judge")
    tune2, held2 = split_tune_held_out(grown, pinned=pins)

    held_ids = {lb.trace_id for lb in held}
    tune_ids = {lb.trace_id for lb in tune}
    held2_ids = {lb.trace_id for lb in held2}
    tune2_ids = {lb.trace_id for lb in tune2}
    assert held_ids <= held2_ids and tune_ids <= tune2_ids
    assert held2_ids.isdisjoint(tune2_ids)
    assert held2_ids | tune2_ids == {lb.trace_id for lb in grown}
    # New traces still fill toward the 50% ratio.
    assert abs(len(held2_ids) - len(grown) / 2) <= 1

    assert record_split_use(state_path, "judge", tune2, held2) == 2


def test_unpinned_split_is_unchanged_by_empty_pins() -> None:
    labels = _labels(17)
    assert split_tune_held_out(labels, pinned={}) == split_tune_held_out(labels)


def _trace(trace_id: str) -> CanonicalTrace:
    return CanonicalTrace(
        trace_id=trace_id, lineage=TraceLineage(external_trace_id=trace_id),
        messages=[
            Message(role="user", step_index=0, content=f"Question {trace_id}"),
            Message(role="assistant", step_index=1, content="Answer"),
        ],
    )


def test_one_mode_cannot_dominate_regression_set() -> None:
    traces = [_trace(f"big{i}") for i in range(30)] + [_trace(f"small{i}") for i in range(3)]
    modes = [
        FailureMode(mode_id="big", name="Big", description="common", source="llm",
                    trace_ids=[f"big{i}" for i in range(30)], status="accepted"),
        FailureMode(mode_id="small", name="Small", description="rare", source="llm",
                    trace_ids=[f"small{i}" for i in range(3)], status="accepted"),
    ]
    reg = build_regression_set(traces, modes, ChecksFile(), max_cases=20, max_per_mode=4)
    big = sum("big" in case.failure_mode_ids for case in reg.cases)
    small = sum("small" in case.failure_mode_ids for case in reg.cases)
    assert big == 4
    assert small == 3


def _write_suite(base: Path, cases: list[dict]) -> None:
    (base / "checks.yaml").write_bytes(b"version: 1\nchecks: []\n")
    (base / "regression_set.json").write_text(json.dumps({"version": 1, "cases": cases}), encoding="utf-8")


def test_freeze_detects_drift_and_crlf_is_stable(tmp_path: Path) -> None:
    _write_suite(tmp_path, [])
    suite_lock.write_lock(tmp_path)
    assert suite_lock.verify_lock(tmp_path) == []

    checks = tmp_path / "checks.yaml"
    checks.write_bytes(b"version: 1\r\nchecks: []\r\n")
    assert suite_lock.verify_lock(tmp_path) == []

    checks.write_bytes(b"version: 1\nchecks: [x]\n")
    assert suite_lock.verify_lock(tmp_path) == ["checks.yaml changed since it was frozen."]


def test_suite_warnings_flag_small_and_dominated_sets(tmp_path: Path) -> None:
    cases = [{"bucket": "failure", "failure_mode_ids": ["big"]} for _ in range(5)]
    cases.append({"bucket": "failure", "failure_mode_ids": ["small"]})
    _write_suite(tmp_path, cases)
    warnings = suite_lock.suite_warnings(tmp_path)
    assert any("Only 6 regression cases" in w for w in warnings)
    assert any("'big' covers 5/6" in w for w in warnings)


def test_run_frozen_refuses_unfrozen_suite(tmp_path: Path) -> None:
    _write_suite(tmp_path, [])
    result = CliRunner().invoke(app, ["run", "--frozen", "--demo", "--root", str(tmp_path)])
    assert result.exit_code == 1
    assert "suite.lock not found" in result.output

    assert CliRunner().invoke(app, ["freeze", "--root", str(tmp_path)]).exit_code == 0
    assert suite_lock.verify_lock(tmp_path) == []
