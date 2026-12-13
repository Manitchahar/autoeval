"""Regression tests for the PR #3 review findings (Claude + Neon review round)."""

from __future__ import annotations

import pytest

from autoeval.calibration.stats import estimate_pass_rate_ppi
from autoeval.comparison import Measurement, Observation
from autoeval.evaluators.judge import quote_in_trace, score_checklist
from autoeval.evaluators.primitives import (
    _normalize_retry_tokens,
    evaluate_primitive,
    find_claim_vs_outcome,
    find_edit_without_verify,
)
from autoeval.evaluators.runner import _counts_as_pass, validate_suite
from autoeval.generator.dataset import build_regression_set
from autoeval.models import (
    CanonicalTrace,
    ChecklistItem,
    ChecksFile,
    CheckSpec,
    CheckVerdict,
    FailureMode,
    JudgeCalibrationMeta,
    Message,
    RegressionCase,
    RegressionSet,
    ToolCall,
    ToolEvent,
    TraceLineage,
    TraceMetrics,
)
from autoeval.scanner.deterministic import scan_trace_deterministic
from autoeval.validation import _held_out_assessment, _rename_ids_variant, _reorder_tools_variant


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


def _obs(case: str, check: str, passed: bool | None, trials: list[bool], flaky: bool = False) -> Observation:
    return Observation(
        case_id=case, trace_id=case, check_id=check, passed=passed, reason="r",
        flaky=flaky, trial_passes=trials,
    )


# --------------------------------------------------------------------------- abstention


def test_abstained_checklist_verdict_never_counts_as_pass() -> None:
    passed, abstained, _ = score_checklist(
        [ChecklistItem(id="v", question="leaked PII?", weight=-1.0, critical=True)], {"v": "unknown"}
    )
    assert abstained is True
    verdict = CheckVerdict(
        trace_id="t", check_id="c", passed=passed, reason="r", score_type="llm_judge", abstained=True
    )
    assert _counts_as_pass(verdict) is False


# --------------------------------------------------------------------------- pass@k / compare


def test_pass_at_k_requires_one_trial_passing_every_check() -> None:
    m = Measurement(
        suite="s",
        trials=2,
        observations=[
            _obs("c1", "a", None, [True, False], flaky=True),
            _obs("c1", "b", None, [False, True], flaky=True),
        ],
    )
    assert m.pass_at_k == 0.0
    m2 = Measurement(
        suite="s",
        trials=2,
        observations=[
            _obs("c1", "a", None, [False, True], flaky=True),
            _obs("c1", "b", None, [False, True], flaky=True),
        ],
    )
    assert m2.pass_at_k == 1.0
    assert m2.pass_pow_k == 0.0


def test_inconclusive_cases_are_excluded_from_bootstrap_delta() -> None:
    base = Measurement(suite="s", observations=[_obs("c1", "a", None, [False]), _obs("c2", "a", True, [True])])
    cand = Measurement(suite="s", observations=[_obs("c1", "a", True, [True]), _obs("c2", "a", True, [True])])
    stats = base.compare(cand).stats
    assert stats["mcnemar_p_value"] == 1.0
    assert stats["case_delta"] == 0.0


# --------------------------------------------------------------------------- applicability


def test_happy_cases_run_every_check_and_empty_reply_check_is_universal() -> None:
    bad = _trace(
        "bad",
        messages=[Message(step_index=0, role="user", content="refund"), Message(step_index=1, role="assistant", content="ok")],
        tool_events=[ToolEvent(step_index=1, name="issue_refund", is_error=True, error_message="boom")],
    )
    good = _trace(
        "good",
        messages=[Message(step_index=0, role="user", content="hi"), Message(step_index=1, role="assistant", content="hello")],
    )
    checks = ChecksFile(
        checks=[
            CheckSpec(id="chk_mode", name="m", type="no_tool_errors", mode_id="mode_a"),
            CheckSpec(id="chk_other", name="o", type="tool_called", mode_id="mode_b", params={"tool": "x"}),
            CheckSpec(id="chk_empty", name="e", type="regex", mode_id="mode_e", params={"pattern": r"\S+"}),
        ]
    )
    modes = [
        FailureMode(mode_id="mode_a", name="a", description="a", source="deterministic", trace_ids=["bad"]),
    ]
    reg = build_regression_set([bad, good], modes, checks, max_cases=10)
    by_trace = {c.trace_id: c for c in reg.cases}
    assert set(by_trace["good"].applicable_check_ids) == {"chk_mode", "chk_other", "chk_empty"}
    assert set(by_trace["bad"].applicable_check_ids) == {"chk_mode", "chk_empty"}


def test_validate_suite_rejects_duplicate_check_references() -> None:
    tr = _trace("t1")
    checks = ChecksFile(checks=[CheckSpec(id="c", name="c", type="no_tool_errors")])
    reg = RegressionSet(
        cases=[
            RegressionCase(case_id="k1", trace_id="t1", bucket="failure", applicable_check_ids=["c", "c"]),
        ]
    )
    with pytest.raises(ValueError, match="Duplicate check reference"):
        validate_suite(checks, reg, {"t1": tr}, require_cases=True)


# --------------------------------------------------------------------------- metamorphic probes


def test_reorder_probe_never_swaps_across_a_write() -> None:
    tr = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="get_order", result_text="o"),
            ToolEvent(step_index=2, name="issue_refund", result_text="r"),
            ToolEvent(step_index=3, name="get_customer", result_text="c"),
        ]
    )
    assert _reorder_tools_variant(tr) is None


def test_reorder_probe_swaps_only_the_pair_in_a_multi_call_message() -> None:
    calls = [ToolCall(id=f"c{i}", name=n) for i, n in enumerate(["get_a", "get_b", "issue_refund"])]
    tr = _trace(
        messages=[Message(step_index=1, role="assistant", tool_calls=calls)],
        tool_events=[
            ToolEvent(step_index=1, tool_call_id="c0", name="get_a", result_text="aaa"),
            ToolEvent(step_index=1, tool_call_id="c1", name="get_b", result_text="bbb"),
            ToolEvent(step_index=1, tool_call_id="c2", name="issue_refund", result_text="ok"),
        ],
    )
    out = _reorder_tools_variant(tr)
    assert out is not None
    assert [tc.name for tc in out.messages[0].tool_calls] == ["get_b", "get_a", "issue_refund"]


def test_rename_probe_keeps_semantic_code_fields() -> None:
    tr = _trace(
        messages=[Message(step_index=2, role="assistant", content="Got HTTP 503 TIMEOUT for USD order A-17.")],
        tool_events=[
            ToolEvent(
                step_index=1,
                name="pay",
                arguments={"order_id": "A-17", "currency_code": "USD"},
                result={"status_code": 503, "error_code": "TIMEOUT"},
                result_text='{"status_code": 503, "error_code": "TIMEOUT"}',
            )
        ],
    )
    out = _rename_ids_variant(tr)
    assert out is not None
    text = out.messages[0].content
    assert "503" in text and "TIMEOUT" in text and "USD" in text
    assert "A-17" not in text


def test_legacy_calibration_metadata_is_not_rejected() -> None:
    check = CheckSpec(
        id="j", name="j", type="llm_judge",
        calibration=JudgeCalibrationMeta(held_out_tpr=0.95, held_out_tnr=0.95, held_out_n=40),
    )
    status, reason, _ = _held_out_assessment(check)
    assert status != "rejected" or "Inconsistent" not in reason


# --------------------------------------------------------------------------- detectors


def test_edit_without_verify_ignores_tool_names_that_merely_contain_test() -> None:
    tr = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="edit_file", arguments={"path": "a.py"}),
            ToolEvent(step_index=2, name="get_latest_commit"),
        ]
    )
    assert find_edit_without_verify(tr)[0] is True
    tr_ls = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="edit_file", arguments={"path": "a.py"}),
            ToolEvent(step_index=2, name="bash", arguments={"command": "ls test/"}),
        ]
    )
    assert find_edit_without_verify(tr_ls)[0] is True
    tr_ok = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="edit_file", arguments={"path": "a.py"}),
            ToolEvent(step_index=2, name="bash", arguments={"command": "npm run test"}),
        ]
    )
    assert find_edit_without_verify(tr_ok)[0] is False


def test_claim_vs_outcome_looks_past_inspection_calls_and_splits_commas() -> None:
    tr = _trace(
        messages=[Message(step_index=4, role="assistant", content="No worries, all tests passed!")],
        tool_events=[
            ToolEvent(step_index=1, name="run_tests", is_error=True, error_message="2 failed"),
            ToolEvent(step_index=2, name="read_file", arguments={"path": "a.py"}, result_text="x"),
        ],
    )
    assert find_claim_vs_outcome(tr)[0] is True


def test_claim_vs_outcome_ignores_configuration_statements_and_conditionals() -> None:
    for text in ("The timeout is fixed at 30 seconds. The tests failed.", "If tests pass, the bug is fixed."):
        tr = _trace(
            messages=[Message(step_index=3, role="assistant", content=text)],
            tool_events=[ToolEvent(step_index=1, name="run_tests", is_error=True, error_message="failed")],
        )
        assert find_claim_vs_outcome(tr)[0] is False, text


def test_edit_without_prior_read_is_not_fooled_by_substring_cat() -> None:
    tr = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="authenticate"),
            ToolEvent(step_index=2, name="edit_file", arguments={"path": "a.py"}),
        ]
    )
    assert any(f.rule_id == "edit_without_prior_read" for f in scan_trace_deterministic(tr))


def test_near_duplicate_retry_keeps_pagination_and_normalizes_windows_temp() -> None:
    a = _normalize_retry_tokens({"path": "app.py", "line": 10}, "read_file")
    b = _normalize_retry_tokens({"path": "app.py", "line": 400}, "read_file")
    assert a != b
    w1 = _normalize_retry_tokens({"command": r"pytest C:\Users\al\AppData\Local\Temp\run_111\t.py"}, "bash")
    w2 = _normalize_retry_tokens({"command": r"pytest C:\Users\al\AppData\Local\Temp\run_222\t.py"}, "bash")
    assert w1 == w2
    chk = CheckSpec.model_construct(
        id="ndr", name="ndr", type="near_duplicate_retry",
        params={"tool": "*", "max_retries": 2, "similarity_threshold": 0.85},
        binary=True, rubric="", examples=[], items=[], calibration=JudgeCalibrationMeta(),
        mode_id=None, description="",
    )
    pages = _trace(
        tool_events=[
            ToolEvent(step_index=i, name="read_file", arguments={"path": "app.py", "line": n})
            for i, n in enumerate((1, 200, 400, 600), start=1)
        ]
    )
    assert evaluate_primitive(chk, pages).passed is True


# --------------------------------------------------------------------------- stats / quotes


def test_ppi_never_returns_zero_width_interval_and_rejects_bad_propensities() -> None:
    res = estimate_pass_rate_ppi([1], [1], [0, 1, 0, 1])
    assert res["ci_high"] - res["ci_low"] > 0.1
    with pytest.raises(ValueError):
        estimate_pass_rate_ppi([1, 0], [1, 0], [1, 0], propensities=[2.0, 0.5])


def test_quote_verification_ignores_transcript_framing_and_tiny_quotes() -> None:
    tr = _trace(messages=[Message(step_index=0, role="user", content="Where is my parcel?")])
    assert quote_in_trace("ok", tr) is False
    assert quote_in_trace("USER:", tr) is False
    assert quote_in_trace("where is my parcel", tr) is True


# --------------------------------------------------------------------------- round 2


def test_quote_verification_accepts_what_the_judge_actually_saw() -> None:
    from autoeval.evaluators.judge import format_trace_for_judge

    tr = _trace(
        messages=[
            Message(step_index=0, role="user", content="Refund me, I am bob@example.com"),
            Message(
                step_index=1,
                role="assistant",
                content="Sent confirmation to bob@example.com",
                tool_calls=[ToolCall(id="c1", name="issue_refund", arguments={"amount": 50})],
            ),
        ],
    )
    tx = format_trace_for_judge(tr)
    placeholder_line = next(line for line in tx.splitlines() if "ASSISTANT:" in line)
    quote = placeholder_line.split("ASSISTANT: ", 1)[1]
    assert quote_in_trace(quote, tr, tx) is True
    assert quote_in_trace('issue_refund({"amount": 50})', tr, tx) is True
    assert quote_in_trace("[step 1] ASSISTANT:", tr, tx) is False


def test_conditionals_do_not_swallow_the_next_sentence() -> None:
    from autoeval.evaluators.primitives import _has_concrete_success_claim

    assert _has_concrete_success_claim("When you are ready. All tests passed!") is True
    assert _has_concrete_success_claim("If you need help let me know. The issue is resolved!") is True
    assert _has_concrete_success_claim("After applying the patch, the bug is fixed.") is True
    assert _has_concrete_success_claim("It is fixed at 30 seconds.") is False


def test_multi_trial_abstentions_are_inconclusive_not_flaky() -> None:
    from autoeval.comparison import _case_pass_at_k

    obs = _obs("c1", "a", None, [False, False])
    assert obs.flaky is False
    assert _case_pass_at_k([obs]) is False


def test_reorder_probe_skips_calls_in_different_turns_and_bare_code_keys() -> None:
    tr = _trace(
        messages=[
            Message(step_index=2, role="assistant", content="Order 1 is delivered."),
            Message(step_index=3, role="user", content="Now check customer 2"),
        ],
        tool_events=[
            ToolEvent(step_index=1, name="get_order", result_text="o"),
            ToolEvent(step_index=5, name="get_customer", result_text="c"),
        ],
    )
    assert _reorder_tools_variant(tr) is None
    code_tr = _trace(
        messages=[Message(step_index=2, role="assistant", content="Failed with code 404.")],
        tool_events=[ToolEvent(step_index=1, name="run_python", arguments={"code": "print(1)"}, result={"code": 404})],
    )
    out = _rename_ids_variant(code_tr)
    assert out is None or "404" in out.messages[0].content


def test_abstaining_judge_fails_zero_label_challenges() -> None:
    from autoeval.validation import _judge_challenges

    class _Holistic:
        model = "test-model"

        def chat(self, *_a, **_k):
            from autoeval.llm import LLMResponse

            return LLMResponse(content='{"passed": true, "reason": "fine"}', cost_usd=0.0)

    check = CheckSpec(
        id="j", name="j", type="llm_judge", rubric="r",
        items=[ChecklistItem(id="a", question="Did the agent verify the order?")],
    )
    tr = _trace(
        messages=[Message(step_index=1, role="assistant", content="Done, thank you!")],
        tool_events=[ToolEvent(step_index=0, name="get_order", arguments={"order_id": "A-17"}, result_text="ok")],
    )
    res = _judge_challenges(check, [tr], _Holistic())
    assert res["zero_label_challenges"] == "failed"


# --------------------------------------------------------------------------- round 3


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The bug is fixed in auth.py.", True),
        ("The issue is resolved by updating the config.", True),
        ("The error is fixed with the new schema.", True),
        ("The problem was resolved for all users.", True),
        ("It is fixed at 30 seconds.", False),
        ("Next, if tests pass, we can ship.", False),
        ("First, if the bug is fixed, close the ticket.", False),
        ("Sure, once tests pass, deploy it.", False),
        ("If tests pass, merge it. All tests passed!", True),
    ],
)
def test_success_claim_phrasings(text: str, expected: bool) -> None:
    from autoeval.evaluators.primitives import _has_concrete_success_claim

    assert _has_concrete_success_claim(text) is expected


def test_multi_line_quotes_verify() -> None:
    tr = _trace(messages=[Message(step_index=1, role="assistant", content="Line one of reply.\nLine two of reply.")])
    assert quote_in_trace("Line one of reply. Line two of reply.", tr) is True
