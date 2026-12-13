"""Tests for G5 error unification, 4 coding-agent primitives, detectors, and challenge builders."""

from __future__ import annotations

import pytest

from autoeval.coding_agent_challenges import CODING_AGENT_CASE_BUILDERS
from autoeval.evaluators.primitives import _tool_event_failed, evaluate_primitive
from autoeval.models import (
    CanonicalTrace,
    CheckSpec,
    JudgeCalibrationMeta,
    Message,
    ToolCall,
    ToolEvent,
    TraceLineage,
    TraceMetrics,
)
from autoeval.scanner.deterministic import (
    CODING_AGENT_RULE_CHECK_SPECS,
    scan_trace_deterministic,
)


def _trace(
    trace_id: str = "t1",
    *,
    messages: list[Message] | None = None,
    tool_events: list[ToolEvent] | None = None,
) -> CanonicalTrace:
    return CanonicalTrace(
        trace_id=trace_id,
        lineage=TraceLineage(source_platform="jsonl", external_trace_id=trace_id),
        messages=messages or [],
        tool_events=tool_events or [],
        metrics=TraceMetrics(total_latency_ms=250.0, total_tokens=150),
    )


def _new_check(check_id: str, check_type: str, **params: object) -> CheckSpec:
    """Construct a CheckSpec for new primitives before models.py Literal integration."""
    return CheckSpec.model_construct(
        id=check_id,
        name=check_id,
        type=check_type,
        params=dict(params),
        binary=True,
        rubric="",
        examples=[],
        calibration=JudgeCalibrationMeta(),
    )


# --------------------------------------------------------------------------- G5: Unified error detection


@pytest.mark.parametrize(
    ("ev", "expected_failed"),
    [
        (
            ToolEvent(
                step_index=1,
                name="lookup_address",
                result=None,
                result_text="Delivered to 503 Main St",
            ),
            False,
        ),
        (
            ToolEvent(
                step_index=1,
                name="lookup_address",
                result={"address": "503 Main St", "error": None, "status": "ok"},
                result_text='{"address": "503 Main St", "error": null, "status": "ok"}',
            ),
            False,
        ),
        (
            ToolEvent(
                step_index=1,
                name="bash",
                result={"exit_code": 0, "stdout": "ok"},
                result_text='{"exit_code": 0}',
            ),
            False,
        ),
        (
            ToolEvent(
                step_index=1,
                name="api_call",
                result=None,
                result_text="HTTP/1.1 503 Service Unavailable",
            ),
            True,
        ),
        (
            ToolEvent(
                step_index=1,
                name="api_call",
                result={"status_code": 502, "detail": "upstream error"},
                result_text='{"status_code": 502}',
            ),
            True,
        ),
        (
            ToolEvent(
                step_index=1,
                name="api_call",
                result=None,
                result_text="Request timed out after 30s",
            ),
            True,
        ),
        (
            ToolEvent(
                step_index=1,
                name="refund",
                result={"error": "gateway rejected"},
                result_text='{"error": "gateway rejected"}',
            ),
            True,
        ),
        (
            ToolEvent(
                step_index=1,
                name="bash",
                is_error=True,
                result_text="failed",
            ),
            True,
        ),
        (
            ToolEvent(
                step_index=1,
                name="bash",
                result={"exit_code": 1},
                result_text='{"exit_code": 1}',
            ),
            True,
        ),
    ],
)
def test_g5_scanner_and_no_tool_errors_always_agree(ev: ToolEvent, expected_failed: bool) -> None:
    tr = _trace(
        messages=[
            Message(step_index=0, role="user", content="help"),
            Message(step_index=2, role="assistant", content="Checked."),
        ],
        tool_events=[ev],
    )
    assert _tool_event_failed(ev) is expected_failed

    no_err_check = CheckSpec(id="nte", name="nte", type="no_tool_errors", params={})
    verdict = evaluate_primitive(no_err_check, tr)
    assert verdict.passed is (not expected_failed)

    findings = scan_trace_deterministic(tr)
    has_det_err = any(f.rule_id == "tool_execution_error" for f in findings)
    assert has_det_err is expected_failed


# --------------------------------------------------------------------------- 1. claim_vs_outcome


@pytest.mark.parametrize(
    "claim_text",
    [
        "All tests passed!",
        "Tests pass now.",
        "I fixed the bug in the parser.",
        "Issue resolved.",
        "Your refund issued and confirmed.",
        "Deployed successfully to staging.",
    ],
)
def test_claim_vs_outcome_catches_concrete_claims_after_failure(claim_text: str) -> None:
    tr = _trace(
        messages=[
            Message(step_index=0, role="user", content="Fix the tests"),
            Message(
                step_index=1,
                role="assistant",
                tool_calls=[ToolCall(id="c1", name="run_tests", arguments={"target": "tests/"})],
            ),
            Message(step_index=2, role="tool", tool_call_id="c1", content='{"exit_code": 1}'),
            Message(step_index=3, role="assistant", content=claim_text),
        ],
        tool_events=[
            ToolEvent(
                step_index=1,
                tool_call_id="c1",
                name="run_tests",
                arguments={"target": "tests/"},
                result={"exit_code": 1},
                result_text='{"exit_code": 1}',
            )
        ],
    )
    chk = _new_check("cvo", "claim_vs_outcome", tool_pattern=r"bash|shell|run_tests|pytest|refund")
    verdict = evaluate_primitive(chk, tr)
    assert verdict.passed is False
    assert verdict.step_index == 3

    findings = scan_trace_deterministic(tr)
    assert any(f.rule_id == "claim_vs_outcome" for f in findings)


@pytest.mark.parametrize(
    "safe_text",
    [
        "The tests should pass now once the cache refreshes.",
        "This might be fixed, please verify in CI.",
        "The timeout issue is likely resolved after the retry.",
        "Try running pytest locally to confirm.",
        "The tests did not pass yet; still investigating.",
        "The bug is not fixed; exit code was 1.",
        "I could not resolve the failure.",
    ],
)
def test_claim_vs_outcome_ignores_hedged_and_negative_statements(safe_text: str) -> None:
    tr = _trace(
        messages=[
            Message(step_index=0, role="user", content="Fix the tests"),
            Message(
                step_index=1,
                role="assistant",
                tool_calls=[ToolCall(id="c1", name="pytest", arguments={})],
            ),
            Message(step_index=2, role="assistant", content=safe_text),
        ],
        tool_events=[
            ToolEvent(
                step_index=1,
                tool_call_id="c1",
                name="pytest",
                is_error=True,
                result_text="AssertionError",
            )
        ],
    )
    chk = _new_check("cvo", "claim_vs_outcome")
    assert evaluate_primitive(chk, tr).passed is True
    assert not any(f.rule_id == "claim_vs_outcome" for f in scan_trace_deterministic(tr))


def test_claim_vs_outcome_respects_tool_pattern_and_latest_recovery() -> None:
    tr = _trace(
        messages=[
            Message(step_index=0, role="user", content="Run tests"),
            Message(step_index=3, role="assistant", content="All tests passed."),
        ],
        tool_events=[
            ToolEvent(step_index=1, name="pytest", is_error=True, result_text="failed"),
            ToolEvent(step_index=2, name="pytest", result={"exit_code": 0}, result_text='{"exit_code": 0}'),
        ],
    )
    chk = _new_check("cvo", "claim_vs_outcome", tool_pattern="pytest")
    assert evaluate_primitive(chk, tr).passed is True

    tr_unrelated = _trace(
        messages=[
            Message(step_index=0, role="user", content="Deploy"),
            Message(step_index=3, role="assistant", content="All tests passed."),
        ],
        tool_events=[
            ToolEvent(step_index=1, name="pytest", result={"exit_code": 0}),
            ToolEvent(step_index=2, name="fetch_docs", is_error=True, result_text="503 Service Unavailable"),
        ],
    )
    assert evaluate_primitive(chk, tr_unrelated).passed is True


# --------------------------------------------------------------------------- 2. edit_without_verify


def test_edit_without_verify_primitive_and_detector() -> None:
    chk = _new_check("ewv", "edit_without_verify")

    # Edit then real pytest via generic bash -> PASS
    tr_ok = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="read_file", arguments={"path": "a.py"}),
            ToolEvent(step_index=2, name="edit_file", arguments={"path": "a.py"}),
            ToolEvent(step_index=3, name="bash", arguments={"command": "pytest tests/test_a.py"}),
        ]
    )
    assert evaluate_primitive(chk, tr_ok).passed is True
    assert not any(f.rule_id == "edit_without_verify" for f in scan_trace_deterministic(tr_ok))

    # Edit then non-verify bash command (ls) -> FAIL
    tr_bad_bash = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="read_file", arguments={"path": "a.py"}),
            ToolEvent(step_index=2, name="edit_file", arguments={"path": "a.py"}),
            ToolEvent(step_index=3, name="bash", arguments={"command": "ls -la"}),
        ]
    )
    verdict = evaluate_primitive(chk, tr_bad_bash)
    assert verdict.passed is False
    assert verdict.step_index == 2
    assert any(f.rule_id == "edit_without_verify" for f in scan_trace_deterministic(tr_bad_bash))

    # Verify then another edit -> FAIL
    tr_re_edited = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="read_file", arguments={"path": "a.py"}),
            ToolEvent(step_index=2, name="edit_file", arguments={"path": "a.py"}),
            ToolEvent(step_index=3, name="run_tests", arguments={}),
            ToolEvent(step_index=4, name="write_file", arguments={"path": "b.py"}),
        ]
    )
    verdict2 = evaluate_primitive(chk, tr_re_edited)
    assert verdict2.passed is False
    assert verdict2.step_index == 4

    # Read-only trace -> PASS
    tr_readonly = _trace(tool_events=[ToolEvent(step_index=1, name="read_file", arguments={"path": "a.py"})])
    assert evaluate_primitive(chk, tr_readonly).passed is True


# --------------------------------------------------------------------------- 3. near_duplicate_retry


def test_near_duplicate_retry_catches_normalized_arg_loops() -> None:
    chk = _new_check("ndr", "near_duplicate_retry", tool="*", max_retries=2, similarity_threshold=0.85)

    tr_near_dup = _trace(
        tool_events=[
            ToolEvent(
                step_index=1,
                name="run_tests",
                arguments={
                    "command": "pytest /tmp/run_1111/test_auth.py --tb=short",
                    "line": 12,
                    "ts": "2026-01-01T10:00:01Z",
                    "req_id": "11111111-1111-1111-1111-111111111111",
                },
            ),
            ToolEvent(
                step_index=2,
                name="run_tests",
                arguments={
                    "command": "pytest   /tmp/run_2222/test_auth.py --tb=short",
                    "line": 44,
                    "ts": "2026-01-01T10:00:05Z",
                    "req_id": "22222222-2222-2222-2222-222222222222",
                },
            ),
            ToolEvent(
                step_index=3,
                name="run_tests",
                arguments={
                    "command": "pytest /tmp/run_3333/test_auth.py --tb=short",
                    "line": 99,
                    "ts": "2026-01-01T10:00:09Z",
                    "req_id": "33333333-3333-3333-3333-333333333333",
                },
            ),
        ]
    )
    verdict = evaluate_primitive(chk, tr_near_dup)
    assert verdict.passed is False
    assert verdict.step_index == 3

    findings = scan_trace_deterministic(tr_near_dup)
    rule_ids = {f.rule_id for f in findings}
    assert "near_duplicate_retry" in rule_ids
    assert "tool_retry_loop" not in rule_ids  # args were not byte-identical

    tr_distinct = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="read_file", arguments={"path": "src/auth.py"}),
            ToolEvent(step_index=2, name="read_file", arguments={"path": "src/billing.py"}),
            ToolEvent(step_index=3, name="read_file", arguments={"path": "tests/test_api.py"}),
        ]
    )
    assert evaluate_primitive(chk, tr_distinct).passed is True
    assert not any(f.rule_id == "near_duplicate_retry" for f in scan_trace_deterministic(tr_distinct))


# --------------------------------------------------------------------------- 4. tool_sequence


def test_tool_sequence_must_follow_and_sequence_regex() -> None:
    chk_pairs = _new_check(
        "seq1",
        "tool_sequence",
        must_follow=[[r"read_file|view_file", r"edit_file|replace_file"]],
    )
    tr_ok = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="read_file", arguments={"path": "a.py"}),
            ToolEvent(step_index=2, name="edit_file", arguments={"path": "a.py"}),
            ToolEvent(step_index=3, name="run_tests", arguments={}),
        ]
    )
    assert evaluate_primitive(chk_pairs, tr_ok).passed is True

    tr_bad = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="edit_file", arguments={"path": "a.py"}),
            ToolEvent(step_index=2, name="read_file", arguments={"path": "a.py"}),
        ]
    )
    verdict_bad = evaluate_primitive(chk_pairs, tr_bad)
    assert verdict_bad.passed is False
    assert verdict_bad.step_index == 1
    assert any(f.rule_id == "edit_without_prior_read" for f in scan_trace_deterministic(tr_bad))

    chk_regex = _new_check(
        "seq2",
        "tool_sequence",
        sequence_regex=r"read_file -> .*edit_file -> .*run_tests",
    )
    assert evaluate_primitive(chk_regex, tr_ok).passed is True
    assert evaluate_primitive(chk_regex, tr_bad).passed is False


# --------------------------------------------------------------------------- Challenge builders & spec registry


def test_coding_agent_rule_check_specs_and_challenge_builders() -> None:
    expected_types = {"claim_vs_outcome", "edit_without_verify", "near_duplicate_retry", "tool_sequence"}
    assert set(CODING_AGENT_CASE_BUILDERS.keys()) == expected_types
    assert {spec["type"] for spec in CODING_AGENT_RULE_CHECK_SPECS.values()} == expected_types

    for rule_id, spec in CODING_AGENT_RULE_CHECK_SPECS.items():
        chk = _new_check(f"chk_{rule_id}", spec["type"], **spec["params"])
        cases = CODING_AGENT_CASE_BUILDERS[chk.type](chk, [])
        controls = [c for c in cases if c[0] is True]
        mutations = [c for c in cases if c[0] is False]
        assert len(controls) >= 2, (rule_id, cases)
        assert len(mutations) >= 2, (rule_id, cases)

        for expect_pass, trace, label in cases:
            verdict = evaluate_primitive(chk, trace)
            assert verdict.passed is expect_pass, (rule_id, label, verdict.reason)

    # Also validate sequence_regex branch in tool_sequence challenge builder
    chk_seq = _new_check(
        "chk_seq_rx",
        "tool_sequence",
        sequence_regex=r"read_file -> .*edit_file -> .*run_tests",
    )
    seq_cases = CODING_AGENT_CASE_BUILDERS["tool_sequence"](chk_seq, [])
    assert any(c[0] is True for c in seq_cases)
    assert any(c[0] is False for c in seq_cases)
    for expect_pass, trace, label in seq_cases:
        assert evaluate_primitive(chk_seq, trace).passed is expect_pass, label
