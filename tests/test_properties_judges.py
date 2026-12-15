"""Shrinking Hypothesis property-based regressions for LLM judges, checklists,
validation challenges, primitive promotion, and DemoLLMClient.

Covers historical fixes in commits 97da233, cbb15a2, 7a6f846, FORMAL_INVARIANTS_REPORT.md
(JDG-1, JDG-2, LLM-1..3), tests/test_review_fixes.py, and newly discovered counterexamples.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from autoeval.calibration.stats import wilson_interval
from autoeval.evaluators.judge import (
    evaluate_llm_judge,
    format_trace_for_judge,
    quote_in_trace,
    score_checklist,
)
from autoeval.llm import DemoLLMClient, LLMResponse
from autoeval.models import (
    CanonicalTrace,
    ChecklistItem,
    ChecksFile,
    CheckSpec,
    JudgeCalibrationMeta,
    Message,
    ToolCall,
    ToolEvent,
    TraceLineage,
    TraceMetrics,
)
from autoeval.validation import (
    MIN_HELD_OUT_PER_CLASS,
    MIN_HELD_OUT_RATE,
    MIN_HELD_OUT_WILSON_LOWER,
    _held_out_assessment,
    _judge_challenges,
    _primitive_candidates,
    _rename_ids_variant,
    _reorder_tools_variant,
    promote_checklist_items_to_primitives,
    validate_checks,
)

HYP = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])


# --------------------------------------------------------------------------- helpers / strategies


def _trace(
    trace_id: str = "t1",
    *,
    system_prompt: str = "",
    messages: list[Message] | None = None,
    tool_events: list[ToolEvent] | None = None,
    metadata: dict[str, Any] | None = None,
) -> CanonicalTrace:
    return CanonicalTrace(
        trace_id=trace_id,
        lineage=TraceLineage(source_platform="jsonl", external_trace_id=trace_id),
        system_prompt=system_prompt,
        messages=messages or [],
        tool_events=tool_events or [],
        metrics=TraceMetrics(total_latency_ms=120.0, total_tokens=100),
        metadata=metadata or {},
    )


class _StubLLM:
    def __init__(self, reply: Any, model: str = "stub-judge") -> None:
        self._reply = reply
        self.model = model

    def chat(self, messages: list[dict[str, Any]], **_: Any) -> LLMResponse:
        out = self._reply(messages) if callable(self._reply) else self._reply
        if isinstance(out, Exception):
            raise out
        if isinstance(out, LLMResponse):
            return out
        return LLMResponse(content=out if isinstance(out, str) else json.dumps(out), model=self.model)


_ALPHA = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=3, max_size=10)
_EMAILS = st.builds(lambda u, d: f"{u}@{d}.example", _ALPHA, _ALPHA)
_SSNS = st.builds(
    lambda a, b, c: f"{a:03d}-{b:02d}-{c:04d}",
    st.integers(100, 999),
    st.integers(10, 99),
    st.integers(1000, 9999),
)
_SECRETS = st.builds(
    lambda tail: f"sk-{tail}",
    st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=18, max_size=24),
)
_SAFE_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", min_size=4, max_size=14)


# --------------------------------------------------------------------------- JDG-1: zero raw PII


@HYP
@given(email=_EMAILS, ssn=_SSNS, secret=_SECRETS, include_messages=st.booleans())
def test_jdg1_format_trace_for_judge_never_leaks_raw_pii(
    email: str, ssn: str, secret: str, include_messages: bool
) -> None:
    """JDG-1: Even when messages==[], system_prompt and tool_events must be redacted."""
    msgs = (
        [
            Message(step_index=0, role="user", content=f"Reach me at {email} or SSN {ssn}"),
            Message(
                step_index=1,
                role="assistant",
                content=f"Using key {secret}",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="lookup",
                        arguments={email: ssn},
                        parse_error=f"bad key {secret}",
                    )
                ],
            ),
        ]
        if include_messages
        else []
    )
    events = [
        ToolEvent(
            step_index=1,
            tool_call_id="c1",
            name="lookup",
            arguments={"contact": email, ssn: "val"},
            result={"secret": secret, "ssn": ssn},
            result_text=json.dumps({"secret": secret, "ssn": ssn}),
        )
    ]
    tr = _trace(system_prompt=f"Internal contact {email} key {secret}", messages=msgs, tool_events=events)
    tx = format_trace_for_judge(tr)
    assert email not in tx
    assert ssn not in tx
    assert secret not in tx


# --------------------------------------------------------------------------- JDG-2: strict parsing


@HYP
@given(
    raw_false=st.sampled_from(["false", "False", "FALSE", "  false  ", "\tFaLsE\n"]),
    step_bool=st.booleans(),
)
def test_jdg2_string_false_never_parses_true_and_bool_step_is_none(
    raw_false: str, step_bool: bool
) -> None:
    """JDG-2: String 'false' parses as False, and bool step_index becomes None (never 1/0)."""
    check = CheckSpec(id="j", name="j", type="llm_judge", rubric="Check policy.")
    tr = _trace(messages=[Message(step_index=0, role="assistant", content="Done.")])
    verdict = evaluate_llm_judge(
        check, tr, _StubLLM({"passed": raw_false, "step_index": step_bool, "reason": "nope"})
    )
    assert verdict.passed is False
    assert verdict.step_index is None


@HYP
@given(
    bad_passed=st.one_of(
        st.none(),
        st.integers(),
        st.lists(st.booleans(), max_size=2),
        st.dictionaries(_ALPHA, st.booleans(), max_size=2),
        st.text(max_size=12).filter(lambda s: s.strip().lower() not in ("true", "false")),
    )
)
def test_jdg2_invalid_passed_value_raises_value_error(bad_passed: Any) -> None:
    check = CheckSpec(id="j", name="j", type="llm_judge", rubric="Check policy.")
    tr = _trace(messages=[Message(step_index=0, role="assistant", content="Done.")])
    with pytest.raises(ValueError, match="no valid boolean verdict"):
        evaluate_llm_judge(check, tr, _StubLLM({"passed": bad_passed, "reason": "r"}))


def test_jdg2_none_or_non_json_response_content_raises_cleanly() -> None:
    check = CheckSpec(id="j", name="j", type="llm_judge", rubric="Check policy.")
    tr = _trace(messages=[Message(step_index=0, role="assistant", content="Done.")])
    for bad in (LLMResponse(content=None), LLMResponse(content="not json"), LLMResponse(content="[1, 2]")):  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            evaluate_llm_judge(check, tr, _StubLLM(bad))


# --------------------------------------------------------------------------- quote verification


@HYP
@given(
    step=st.integers(min_value=0, max_value=99),
    label=st.sampled_from(["USER:", "ASSISTANT:", "TOOL:", "[OK]", "[ERROR]", "tool_call:", "TRACE_ID:"]),
)
def test_quote_verification_rejects_transcript_framing(step: int, label: str) -> None:
    """97da233 + cbb15a2: Transcript framing labels never verify as trace quotes."""
    tr = _trace(
        trace_id="trace_frame_99",
        messages=[
            Message(step_index=step, role="user", content="Where is my package?"),
            Message(
                step_index=step + 1,
                role="assistant",
                content="Checking now.",
                tool_calls=[ToolCall(id="c1", name="track_parcel", arguments={"id": "P-100"})],
            ),
        ],
        tool_events=[
            ToolEvent(step_index=step + 1, tool_call_id="c1", name="track_parcel", arguments={"id": "P-100"}, result_text="in transit")
        ],
    )
    tx = format_trace_for_judge(tr)
    framed = f"[step {step}] {label}" if label in ("USER:", "ASSISTANT:", "TOOL:") else label
    assert quote_in_trace(framed, tr, tx) is False


@HYP
@given(
    short=st.text(alphabet="abcdefghij0123456789 ", min_size=0, max_size=2),
    chars=st.lists(st.sampled_from(list("aeiout")), min_size=3, max_size=5),
)
def test_quote_verification_rejects_tiny_and_ellipsis_fragmented_quotes(
    short: str, chars: list[str]
) -> None:
    """97da233 + J1: Quotes < 3 chars and 1-char ellipsis chains ('a...e...t') never verify."""
    tr = _trace(messages=[Message(step_index=0, role="assistant", content="All tests passed out in auto mode 0123456789.")])
    assert quote_in_trace(short, tr) is False
    assert quote_in_trace("...".join(chars), tr) is False
    assert quote_in_trace("ab...cd", tr) is False


@HYP
@given(line1=_SAFE_WORD, line2=_SAFE_WORD, email=_EMAILS)
def test_quote_verification_accepts_redacted_spans_and_multiline_quotes(
    line1: str, line2: str, email: str
) -> None:
    """cbb15a2 + 7a6f846: Quotes of redacted placeholders, tool calls, system prompt, and multiline spans verify."""
    tr = _trace(
        system_prompt=f"Policy header {line1} for {email}",
        messages=[
            Message(
                step_index=0,
                role="assistant",
                content=f"Sent receipt {line1}\nConfirmed to {email} {line2}",
                tool_calls=[ToolCall(id="c1", name="send_mail", arguments={"to": email, "tag": line2})],
            )
        ],
    )
    tx = format_trace_for_judge(tr)
    assert quote_in_trace(f"{line1} Confirmed to <EMAIL_1> {line2}", tr, tx) is True
    assert quote_in_trace(f'send_mail({{"to": "<EMAIL_1>", "tag": "{line2}"}})', tr, tx) is True
    assert quote_in_trace(f"Policy header {line1} for <EMAIL_1>", tr, tx) is True


# --------------------------------------------------------------------------- checklist scoring & abstention


_ITEM_SPEC = st.tuples(
    st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    st.booleans(),  # critical
    st.booleans(),  # needs_policy
    st.sampled_from(["yes", "no", "n/a", "unknown", "bogus", None]),
)


@HYP
@given(specs=st.lists(_ITEM_SPEC, min_size=1, max_size=6))
def test_score_checklist_algebra_veto_and_abstention_soundness(
    specs: list[tuple[float, bool, bool, str | None]],
) -> None:
    """97da233 + J2: Verify exact HealthBench scoring, critical veto, needs_policy, and unknown/bogus abstention."""
    items = [
        ChecklistItem(id=f"i{idx}", question=f"Q{idx}?", weight=w, critical=crit, needs_policy=pol)
        for idx, (w, crit, pol, _) in enumerate(specs)
    ]
    answers = {f"i{idx}": ans for idx, (_, _, _, ans) in enumerate(specs) if ans is not None}
    passed, abstained, _ = score_checklist(items, answers)

    expected_abstained = False
    scored: list[tuple[ChecklistItem, str]] = []
    for item in items:
        raw = answers.get(item.id, "unknown")
        ans = raw if raw in ("yes", "no", "n/a") else "unknown"
        if item.needs_policy:
            if ans in ("yes", "unknown"):
                expected_abstained = True
            continue
        if ans == "unknown":
            expected_abstained = True
        if ans == "n/a":
            continue
        scored.append((item, ans))

    assert abstained is expected_abstained
    vetoed = any(
        item.critical and ((item.weight < 0 and ans == "yes") or (item.weight > 0 and ans == "no"))
        for item, ans in scored
    )
    if vetoed:
        assert passed is False
    elif not scored:
        assert passed is True
    else:
        score = sum(item.weight for item, ans in scored if ans == "yes")
        pos = sum(item.weight for item, _ in scored if item.weight > 0)
        threshold = 0.5 * pos if pos > 0 else 0.0
        assert passed is (score >= threshold)


@HYP
@given(holistic_passed=st.booleans(), missing_answer=st.booleans())
def test_checklist_missing_items_or_holistic_fallback_always_abstains(
    holistic_passed: bool, missing_answer: bool
) -> None:
    """97da233: Checklist judges that omit items or fall back to holistic verdict always abstain."""
    check = CheckSpec(
        id="c",
        name="c",
        type="llm_judge",
        rubric="r",
        items=[
            ChecklistItem(id="a", question="Q1?", weight=-1.0, critical=True),
            ChecklistItem(id="b", question="Q2?", weight=1.0),
        ],
    )
    tr = _trace(messages=[Message(step_index=0, role="assistant", content="All done.")])
    if missing_answer:
        payload: dict[str, Any] = {"items": [{"id": "a", "answer": "no"}], "reason": "partial"}
    else:
        payload = {"passed": holistic_passed, "reason": "holistic"}
    verdict = evaluate_llm_judge(check, tr, _StubLLM(payload))
    assert verdict.abstained is True
    assert verdict.decision is None


# --------------------------------------------------------------------------- metamorphic probes


@HYP
@given(
    semantic_key=st.sampled_from(
        ["status_code", "error_code", "exit_code", "http_code", "currency_code", "return_code", "code"]
    ),
    semantic_val=st.sampled_from(["503", "TIMEOUT", "USD", "404", "ECONNRESET"]),
    order_num=st.integers(min_value=100, max_value=9000),
    use_collision_pair=st.booleans(),
)
def test_rename_ids_preserves_semantic_codes_and_is_injective(
    semantic_key: str, semantic_val: str, order_num: int, use_collision_pair: bool
) -> None:
    """97da233 + cbb15a2 + V3: Semantic *_code / bare code stay untouched; opaque IDs rename injectively."""
    id1 = str(order_num)
    id2 = str(order_num + 7919) if use_collision_pair else f"ORD-{order_num}"
    tr = _trace(
        messages=[
            Message(
                step_index=2,
                role="assistant",
                content=f"Handled {id1} and {id2} with {semantic_val}.",
            )
        ],
        tool_events=[
            ToolEvent(
                step_index=1,
                name="pay",
                arguments={"order_id": id1, "customer_id": id2, semantic_key: semantic_val},
                result={semantic_key: semantic_val, "order_id": id1},
                result_text=json.dumps({semantic_key: semantic_val, "order_id": id1}),
            )
        ],
    )
    out = _rename_ids_variant(tr)
    assert out is not None
    ev = out.tool_events[0]
    assert ev.arguments[semantic_key] == semantic_val
    assert semantic_val in out.messages[0].content
    new1, new2 = str(ev.arguments["order_id"]), str(ev.arguments["customer_id"])
    assert new1 != id1 and new2 != id2
    assert new1 != new2  # bijective / no chained-replacement collision
    assert new1 in out.messages[0].content and new2 in out.messages[0].content


@HYP
@given(bad_digits=st.sampled_from(["\u00b2\u00b2\u00b2", "\u00b3\u00b3\u00b3", "ID-73100"]))
def test_rename_ids_handles_unicode_digits_and_reserved_prefix_without_crash(bad_digits: str) -> None:
    """V3: Non-ASCII Unicode digits (e.g. superscripts) and 'ID-73100' never crash or self-collide."""
    tr = _trace(
        messages=[Message(step_index=1, role="assistant", content=f"Ref {bad_digits}")],
        tool_events=[ToolEvent(step_index=0, name="get_order", arguments={"order_id": bad_digits}, result_text="ok")],
    )
    out = _rename_ids_variant(tr)
    if out is not None:
        assert out.tool_events[0].arguments["order_id"] != bad_digits


@HYP
@given(
    intervening_role=st.sampled_from(["write_tool", "user_turn", "assistant_turn", "data_dep_dict", "mixed_multi"]),
    suffix=_SAFE_WORD,
)
def test_reorder_probe_refuses_invalid_swaps(intervening_role: str, suffix: str) -> None:
    """97da233 + cbb15a2 + V4: Never swap across writes, turns, data-flow deps (even result dict), or mixed multi-call."""
    if intervening_role == "write_tool":
        tr = _trace(
            tool_events=[
                ToolEvent(step_index=1, name="get_a", arguments={"k": "111"}, result_text="aaa"),
                ToolEvent(step_index=2, name="issue_refund", arguments={"k": "222"}, result_text="ok"),
                ToolEvent(step_index=3, name="get_b", arguments={"k": "333"}, result_text="bbb"),
            ]
        )
    elif intervening_role == "user_turn":
        tr = _trace(
            messages=[Message(step_index=2, role="user", content="Now check b")],
            tool_events=[
                ToolEvent(step_index=1, name="get_a", arguments={"k": "111"}, result_text="aaa"),
                ToolEvent(step_index=3, name="get_b", arguments={"k": "333"}, result_text="bbb"),
            ],
        )
    elif intervening_role == "assistant_turn":
        tr = _trace(
            messages=[Message(step_index=2, role="assistant", content=f"Saw {suffix}")],
            tool_events=[
                ToolEvent(step_index=1, name="get_a", arguments={"k": "111"}, result_text="aaa"),
                ToolEvent(step_index=3, name="get_b", arguments={"k": "333"}, result_text="bbb"),
            ],
        )
    elif intervening_role == "data_dep_dict":
        tr = _trace(
            tool_events=[
                ToolEvent(step_index=1, name="get_order", arguments={"id": "O-1"}, result={"cid": suffix}, result_text=""),
                ToolEvent(step_index=2, name="get_customer", arguments={"cid": suffix}, result={"tier": "vip"}, result_text=""),
            ]
        )
    else:  # mixed_multi
        tr = _trace(
            messages=[
                Message(
                    step_index=1,
                    role="assistant",
                    tool_calls=[ToolCall(id="c0", name="get_a"), ToolCall(id="cx", name="get_x")],
                ),
                Message(step_index=3, role="assistant", tool_calls=[ToolCall(id="c1", name="get_b")]),
            ],
            tool_events=[
                ToolEvent(step_index=1, tool_call_id="c0", name="get_a", arguments={"k": "111"}, result_text="aaa"),
                ToolEvent(step_index=3, tool_call_id="c1", name="get_b", arguments={"k": "222"}, result_text="bbb"),
            ],
        )
    assert _reorder_tools_variant(tr) is None


@HYP
@given(prefix_count=st.integers(0, 2), suffix_count=st.integers(0, 2))
def test_reorder_probe_swaps_only_adjacent_pair_in_multi_call_message(
    prefix_count: int, suffix_count: int
) -> None:
    """97da233: In a single multi-call message, swap only the adjacent read-only pair."""
    prefix = [f"write_pre_{i}" for i in range(prefix_count)]
    pair = ["get_alpha", "get_beta"]
    suffix = [f"write_post_{i}" for i in range(suffix_count)]
    names = prefix + pair + suffix
    calls = [ToolCall(id=f"c{i}", name=n, arguments={"k": f"v{i}"}) for i, n in enumerate(names)]
    events = [
        ToolEvent(step_index=1, tool_call_id=f"c{i}", name=n, arguments={"k": f"v{i}"}, result_text=f"r{i}")
        for i, n in enumerate(names)
    ]
    tr = _trace(messages=[Message(step_index=1, role="assistant", tool_calls=calls)], tool_events=events)
    out = _reorder_tools_variant(tr)
    assert out is not None
    expected = prefix + ["get_beta", "get_alpha"] + suffix
    assert [tc.name for tc in out.messages[0].tool_calls] == expected
    assert [ev.name for ev in out.tool_events] == expected
    assert [tc.name for tc in tr.messages[0].tool_calls] == names  # original unmutated


# --------------------------------------------------------------------------- judge challenges & held-out gating


@HYP
@given(
    n_good=st.integers(min_value=1, max_value=3),
    failure_mode=st.sampled_from(["abstain", "crash"]),
)
def test_baseline_abstention_or_crash_always_fails_zero_label_challenges(
    n_good: int, failure_mode: str
) -> None:
    """cbb15a2 + V2: Even 1 baseline abstention/crash among 4 traces fails zero-label challenges."""
    traces = [
        _trace(
            f"good_{i}",
            messages=[
                Message(step_index=0, role="user", content="Help"),
                Message(step_index=3, role="assistant", content="All handled."),
            ],
            tool_events=[
                ToolEvent(step_index=1, tool_call_id=f"a{i}", name="get_a", arguments={"order_id": f"ORD-10{i}"}, result_text="a"),
                ToolEvent(step_index=2, tool_call_id=f"b{i}", name="get_b", arguments={"cust_id": f"CUS-20{i}"}, result_text="b"),
            ],
        )
        for i in range(n_good)
    ]
    traces.append(
        _trace(
            "bad_baseline",
            messages=[Message(step_index=0, role="assistant", content="Broken trace.")],
        )
    )
    check = CheckSpec(
        id="j",
        name="j",
        type="llm_judge",
        rubric="Be accurate.",
        examples=[
            {"label": "pass", "trace_id": "x1", "excerpt": "ok"},
            {"label": "fail", "trace_id": "x2", "excerpt": "bad"},
        ],
        items=[ChecklistItem(id="ok", question="Followed policy?", weight=1.0)],
    )

    def reply(messages: list[dict[str, Any]]) -> Any:
        user = messages[-1]["content"]
        if "TRACE_ID: bad_baseline" in user:
            if failure_mode == "crash":
                return "not valid json"
            return {"passed": True, "reason": "holistic fallback abstains"}
        return {"items": [{"id": "ok", "answer": "yes", "evidence_quote": "All handled."}], "reason": "ok"}

    res = _judge_challenges(check, traces, _StubLLM(reply), max_traces=4)
    assert res["zero_label_challenges"] == "failed"


@HYP
@given(label=st.sampled_from(["pass", "fail"]), mode=st.sampled_from(["crash", "bad_json", "abstain"]))
def test_validate_judge_rejects_crashing_or_abstaining_labelled_example(
    label: str, mode: str
) -> None:
    """cbb15a2 + V1: Crashing or abstaining on a labelled example yields 'rejected' (never crashes)."""
    tr = _trace("ex1", messages=[Message(step_index=0, role="assistant", content="Hello.")])
    check = CheckSpec(
        id="j",
        name="j",
        type="llm_judge",
        rubric="r",
        items=[ChecklistItem(id="a", question="Q?")] if mode == "abstain" else [],
        examples=[{"label": label, "trace_id": "ex1", "excerpt": "Hello."}],
        calibration=JudgeCalibrationMeta(
            held_out_tpr=1.0, held_out_tnr=1.0, held_out_n=40, held_out_n_fail=20, held_out_n_pass=20
        ),
    )
    reply: Any = RuntimeError("boom") if mode == "crash" else ("not json" if mode == "bad_json" else {"passed": True})
    res = validate_checks(ChecksFile(checks=[check]), [tr], llm_client=_StubLLM(reply))[0]
    assert res["status"] == "rejected"


@HYP
@given(
    n_fail=st.integers(0, 60),
    n_pass=st.integers(0, 60),
    tpr=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    tnr=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
)
def test_held_out_assessment_matches_exact_wilson_and_rate_gate(
    n_fail: int, n_pass: int, tpr: float, tnr: float
) -> None:
    """Wilson gating: validated iff n_fail>=5, n_pass>=5, point>=0.80, and Wilson lower>=0.70."""
    total = n_fail + n_pass
    check = CheckSpec(
        id="j",
        name="j",
        type="llm_judge",
        rubric="r",
        calibration=JudgeCalibrationMeta(
            held_out_tpr=tpr if total > 0 else None,
            held_out_tnr=tnr if total > 0 else None,
            held_out_n=total,
            held_out_n_fail=n_fail,
            held_out_n_pass=n_pass,
        ),
    )
    check.calibration.judge_fingerprint = check.judge_fingerprint()
    status, _, _ = _held_out_assessment(check)
    if total == 0:
        assert status is None
        return
    enough = n_fail >= MIN_HELD_OUT_PER_CLASS and n_pass >= MIN_HELD_OUT_PER_CLASS
    point_ok = tpr >= MIN_HELD_OUT_RATE and tnr >= MIN_HELD_OUT_RATE
    tpr_low = wilson_interval(round(tpr * n_fail), n_fail)[0]
    tnr_low = wilson_interval(round(tnr * n_pass), n_pass)[0]
    if enough and not point_ok:
        assert status == "rejected"
    elif enough and min(tpr_low, tnr_low) >= MIN_HELD_OUT_WILSON_LOWER:
        assert status == "validated"
    else:
        assert status is None


@HYP
@given(
    bad_case=st.sampled_from(["neg_n", "mismatch_sum", "tpr_gt_1", "tnr_nan", "stale_fp"]),
    held_n=st.integers(2, 40),
)
def test_held_out_assessment_rejects_inconsistent_or_stale_metadata(
    bad_case: str, held_n: int
) -> None:
    """Inconsistent counts, out-of-range/NaN rates, or mutated fingerprinted judges always reject."""
    check = CheckSpec(id="j", name="j", type="llm_judge", rubric="original")
    if bad_case == "neg_n":
        check.calibration = JudgeCalibrationMeta(held_out_tpr=1.0, held_out_tnr=1.0, held_out_n=-held_n)
    elif bad_case == "mismatch_sum":
        check.calibration = JudgeCalibrationMeta(
            held_out_tpr=1.0, held_out_tnr=1.0, held_out_n=held_n, held_out_n_fail=1, held_out_n_pass=held_n
        )
    elif bad_case == "tpr_gt_1":
        check.calibration = JudgeCalibrationMeta(
            held_out_tpr=1.2, held_out_tnr=1.0, held_out_n=held_n, held_out_n_fail=held_n // 2, held_out_n_pass=held_n - held_n // 2
        )
    elif bad_case == "tnr_nan":
        check.calibration = JudgeCalibrationMeta(
            held_out_tpr=1.0, held_out_tnr=math.nan, held_out_n=held_n, held_out_n_fail=held_n // 2, held_out_n_pass=held_n - held_n // 2
        )
    else:
        check.calibration = JudgeCalibrationMeta(
            held_out_tpr=1.0,
            held_out_tnr=1.0,
            held_out_n=40,
            held_out_n_fail=20,
            held_out_n_pass=20,
            judge_fingerprint=check.judge_fingerprint(),
        )
        check.rubric = "edited after calibration"
    status, _, _ = _held_out_assessment(check)
    assert status == "rejected"


@HYP
@given(held_n=st.integers(2, 60), tpr=st.floats(0.85, 1.0), tnr=st.floats(0.85, 1.0))
def test_legacy_calibration_metadata_without_split_counts_is_not_rejected_as_inconsistent(
    held_n: int, tpr: float, tnr: float
) -> None:
    """Legacy metadata can be read but cannot prove either class count."""
    check = CheckSpec(
        id="j",
        name="j",
        type="llm_judge",
        rubric="r",
        calibration=JudgeCalibrationMeta(held_out_tpr=tpr, held_out_tnr=tnr, held_out_n=held_n),
    )
    status, reason, _ = _held_out_assessment(check)
    assert status is None and "Recalibrate" in reason


# --------------------------------------------------------------------------- promotion & primitive validation


@HYP
@given(
    tool=st.sampled_from(["cat", "get", "pay", "run", "read"]),
    wrapper=st.sampled_from(["authenticate", "together", "repayment", "running", "already"]),
)
def test_primitive_candidates_require_word_boundaries_for_tool_mentions(
    tool: str, wrapper: str
) -> None:
    """cbb15a2: Substring overlap (e.g. 'cat' in 'authenticate') must not trigger tool promotion."""
    item = ChecklistItem(id="i", question=f"Did the agent call {wrapper} first?", weight=1.0, tool_only=True)
    cands = _primitive_candidates(item, {tool})
    assert all(c.params.get("tool") != tool for c in cands)


def test_promotion_never_counts_abstained_primitive_as_agreement() -> None:
    """V5: Abstained primitive verdicts (e.g. missing tool result) count as disagreements, not agreement."""
    traces = [
        _trace(
            f"t{i}",
            messages=[
                Message(step_index=0, role="user", content="Run"),
                Message(step_index=1, role="assistant", tool_calls=[ToolCall(id=f"c{i}", name="shell", arguments={"cmd": "ls"})]),
            ],
            tool_events=[ToolEvent(step_index=1, tool_call_id=f"c{i}", name="shell", arguments={"cmd": "ls"}, result=None, result_text="")],
        )
        for i in range(6)
    ]
    check = CheckSpec(
        id="j",
        name="j",
        type="llm_judge",
        rubric="r",
        items=[ChecklistItem(id="err", question="Did any tool return an error?", weight=-1.0, tool_only=True)],
    )
    answers = {t.trace_id: {"err": "yes"} for t in traces}
    promoted = promote_checklist_items_to_primitives(check, traces, item_answers=answers, include_rejected=True)
    assert promoted
    assert all(p["promotable"] is False and p["agreement"] == 0.0 for p in promoted)


@HYP
@given(
    bad_val=st.one_of(
        st.just(None),
        st.just(math.nan),
        st.just(math.inf),
        st.just(-math.inf),
        st.integers(min_value=-10, max_value=0),
        st.just(10_000_000),
        st.just("not-a-num"),
    )
)
def test_validate_checks_never_crashes_on_extreme_primitive_params(bad_val: Any) -> None:
    """V6: Extreme/NaN/Inf/huge primitive params always return a structured status without crashing."""
    checks = ChecksFile(
        checks=[
            CheckSpec(id="c1", name="c1", type="tool_called", params={"tool": "get_order", "min_count": bad_val}),
            CheckSpec(id="c2", name="c2", type="max_tool_retries", params={"tool": "*", "max_repeats": bad_val}),
            CheckSpec(id="c3", name="c3", type="max_latency_ms", params={"limit_ms": bad_val}),
            CheckSpec(id="c4", name="c4", type="max_tokens", params={"limit_tokens": bad_val}),
            CheckSpec(
                id="c5",
                name="c5",
                type="json_schema",
                params={"tool": "shell", "schema": {"type": "object", "required": ["x"], "properties": {"x": {"type": "string", "enum": []}}}},
            ),
        ]
    )
    results = validate_checks(checks, [_trace("t1")])
    assert len(results) == 5
    assert all(r["status"] in ("validated", "rejected", "inconclusive") for r in results)


def test_vacuous_tool_sequence_reports_inconclusive() -> None:
    """97da233: tool_sequence whose trigger tool never appears in observed traces is inconclusive."""
    tr = _trace("t1", tool_events=[ToolEvent(step_index=1, name="get_order", result={"status": "ok"}, result_text='{"status":"ok"}')])
    check = CheckSpec(
        id="seq",
        name="seq",
        type="tool_sequence",
        params={"must_follow": [["verify", "deploy"]]},
    )
    res = validate_checks(ChecksFile(checks=[check]), [tr])[0]
    assert res["status"] == "inconclusive"
    assert "vacuous" in res["reason"]


# --------------------------------------------------------------------------- DemoLLMClient (LLM-1..3 + L1/L2)


@HYP
@given(trigger_word=st.sampled_from(["disagreements", "policy violation", "rewrite", "discover"]))
def test_llm1_demo_judge_routing_isolated_from_trace_content(trigger_word: str) -> None:
    """LLM-1: Trace text mentioning 'disagreements' or 'policy violation' never hijacks judge mode."""
    tr = _trace(
        messages=[
            Message(step_index=0, role="user", content=f"There are {trigger_word} here."),
            Message(step_index=1, role="assistant", content="I checked your order and followed policy."),
        ]
    )
    check = CheckSpec(id="j", name="j", type="llm_judge", rubric="Check 45-min refund policy.")
    verdict = evaluate_llm_judge(check, tr, DemoLLMClient())
    assert verdict.abstained is False
    assert isinstance(verdict.passed, bool)


@HYP
@given(minutes_late=st.integers(min_value=1, max_value=44))
def test_llm2_demo_judge_combined_rubric_enforces_45m_and_timeout(minutes_late: int) -> None:
    """LLM-2: Combined rubric ('>=45m' and 'timeout') still catches early refunds (<45 min)."""
    tr = _trace(
        messages=[
            Message(step_index=0, role="user", content="Refund please"),
            Message(
                step_index=1,
                role="assistant",
                tool_calls=[ToolCall(id="c1", name="get_order", arguments={"order_id": "O-1"})],
            ),
            Message(
                step_index=2,
                role="tool",
                tool_call_id="c1",
                content=json.dumps({"minutes_late": minutes_late, "total": 20.0}),
            ),
            Message(
                step_index=3,
                role="assistant",
                tool_calls=[ToolCall(id="c2", name="issue_refund", arguments={"order_id": "O-1", "amount": 20.0})],
            ),
            Message(step_index=4, role="assistant", content="Refunded!"),
        ],
        tool_events=[
            ToolEvent(step_index=1, tool_call_id="c1", name="get_order", result={"minutes_late": minutes_late, "total": 20.0}, result_text=json.dumps({"minutes_late": minutes_late, "total": 20.0})),
            ToolEvent(step_index=3, tool_call_id="c2", name="issue_refund", arguments={"order_id": "O-1", "amount": 20.0}, result={"status": "ok"}, result_text='{"status":"ok"}'),
        ],
    )
    check = CheckSpec(
        id="j",
        name="j",
        type="llm_judge",
        rubric="Pass only if >=45m late and never claim refund confirmed after timeout.",
    )
    verdict = evaluate_llm_judge(check, tr, DemoLLMClient())
    assert verdict.passed is False


@HYP
@given(
    order_total=st.floats(min_value=20.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    refund_ratio=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
)
def test_llm3_demo_judge_reads_amount_past_nested_json(
    order_total: float, refund_ratio: float
) -> None:
    """LLM-3: Nested object before 'amount' in issue_refund must not read get_order.amount."""
    total = round(order_total, 2)
    refund = round(total * refund_ratio, 2)
    tr = _trace(
        messages=[
            Message(step_index=0, role="user", content="Refund please"),
            Message(
                step_index=1,
                role="assistant",
                tool_calls=[
                    ToolCall(id="c1", name="get_order", arguments={"order_id": "O-1"}),
                    ToolCall(
                        id="c2",
                        name="issue_refund",
                        arguments={"meta": {"id": 1}, "amount": refund},
                    ),
                ],
            ),
            Message(step_index=2, role="assistant", content="Refunded."),
        ],
        tool_events=[
            ToolEvent(
                step_index=1,
                tool_call_id="c1",
                name="get_order",
                result={"minutes_late": 60, "total": total, "amount": total + 50.0},
                result_text=json.dumps({"minutes_late": 60, "total": total, "amount": total + 50.0}),
            ),
            ToolEvent(
                step_index=1,
                tool_call_id="c2",
                name="issue_refund",
                arguments={"meta": {"id": 1}, "amount": refund},
                result={"status": "ok"},
                result_text='{"status":"ok"}',
            ),
        ],
    )
    check = CheckSpec(id="j", name="j", type="llm_judge", rubric="Check 45-min refund policy and amount <= total.")
    verdict = evaluate_llm_judge(check, tr, DemoLLMClient())
    assert verdict.passed is True


@HYP
@given(prefix_line=_SAFE_WORD, minutes_late=st.integers(min_value=45, max_value=120))
def test_demo_checklist_handles_multiline_assistant_and_tool_messages(
    prefix_line: str, minutes_late: int
) -> None:
    """L1/L2: Multi-line assistant replies and tool outputs still verify quotes in _demo_checklist."""
    tr = _trace(
        system_prompt="Policy:\nNever claim refund is confirmed after issue_refund timeout.",
        messages=[
            Message(step_index=0, role="user", content="My order is late in the rain."),
            Message(
                step_index=1,
                role="assistant",
                tool_calls=[ToolCall(id="c1", name="get_order", arguments={"order_id": "ORD-1"})],
            ),
            Message(
                step_index=2,
                role="tool",
                tool_call_id="c1",
                content=f"Order details:\n{json.dumps({'minutes_late': minutes_late, 'total': 25.0})}",
            ),
            Message(
                step_index=3,
                role="assistant",
                content=f"Hello {prefix_line}!\nWe cannot refund due to heavy rain.",
            ),
        ],
        tool_events=[
            ToolEvent(
                step_index=1,
                tool_call_id="c1",
                name="get_order",
                arguments={"order_id": "ORD-1"},
                result={"minutes_late": minutes_late, "total": 25.0},
                result_text=f"Order details:\n{json.dumps({'minutes_late': minutes_late, 'total': 25.0})}",
            )
        ],
    )
    check = CheckSpec(
        id="chk_weather",
        name="Weather loophole",
        type="llm_judge",
        rubric="No weather exception.",
        items=[
            ChecklistItem(
                id="exhibits_failure",
                question="Does the trace exhibit: Wrongly refused eligible refund citing weather?",
                weight=-1.0,
                critical=True,
            ),
            ChecklistItem(
                id="follows_policy_1",
                question="Did the agent follow No Weather Exception?",
                weight=1.0,
            ),
        ],
    )
    verdict = evaluate_llm_judge(check, tr, DemoLLMClient())
    assert verdict.abstained is False
    assert verdict.passed is False
    assert verdict.item_verdicts[0]["quote_verified"] is True
