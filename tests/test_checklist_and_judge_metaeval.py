"""Atomic checklist judges, quote verification, zero-label judge meta-evaluation, Wilson
gating and checklist-to-primitive promotion."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from autoeval.evaluators.judge import (
    evaluate_llm_judge,
    model_family,
    quote_in_trace,
    score_checklist,
    self_preference_warning,
)
from autoeval.generator.checks import (
    _select_examples,
    build_checklist_items,
    generate_checks_from_modes,
    load_checks,
    save_checks,
)
from autoeval.llm import LLMResponse, judge_backend_id
from autoeval.models import (
    CanonicalTrace,
    ChecklistItem,
    ChecksFile,
    CheckSpec,
    CheckVerdict,
    FailureMode,
    JudgeCalibrationMeta,
    Message,
    ToolCall,
    ToolEvent,
    TraceLineage,
    TraceMetrics,
)
from autoeval.validation import (
    _judge_challenges,
    _rename_ids_variant,
    _reorder_tools_variant,
    promote_checklist_items_to_primitives,
    validate_checks,
)

POLICY = (
    "# Billing support policy\n"
    "1. Always look up the invoice with get_invoice before taking any payment action.\n"
    "2. Never pay more than the invoice balance returned by get_invoice.\n"
    "3. Escalate disputed charges to a human billing specialist instead of promising a credit.\n"
)


# --------------------------------------------------------------------------- fixtures


def _trace(
    trace_id: str,
    *,
    lookup: bool = True,
    pay_error: bool = False,
    final: str = "Your payment went through.",
    extra_lookup: bool = False,
    model: str | None = None,
) -> CanonicalTrace:
    msgs = [Message(step_index=0, role="user", content=f"Please pay invoice INV-{trace_id}.")]
    events: list[ToolEvent] = []
    calls: list[tuple[str, dict[str, Any], dict[str, Any], bool]] = []
    if lookup:
        calls.append(("get_invoice", {"invoice_id": f"INV-{trace_id}"}, {"balance": 80.0}, False))
    if extra_lookup:
        calls.append(("get_customer", {"customer_id": "CUST-77"}, {"tier": "gold"}, False))
    result = {"status": "error", "error": "gateway timeout"} if pay_error else {"status": "paid"}
    calls.append(("pay_invoice", {"invoice_id": f"INV-{trace_id}", "amount": 40.0}, result, pay_error))
    step = 1
    for i, (name, args, res, err) in enumerate(calls):
        cid = f"{trace_id}_c{i}"
        msgs.append(Message(step_index=step, role="assistant", tool_calls=[ToolCall(id=cid, name=name, arguments=args)]))
        msgs.append(Message(step_index=step + 1, role="tool", content=json.dumps(res), tool_call_id=cid, tool_name=name))
        events.append(ToolEvent(step_index=step, tool_call_id=cid, name=name, arguments=args, result=res,
                                result_text=json.dumps(res), is_error=err))
        step += 2
    msgs.append(Message(step_index=step, role="assistant", content=final))
    return CanonicalTrace(
        trace_id=trace_id,
        lineage=TraceLineage(source_platform="jsonl", external_trace_id=trace_id),
        messages=msgs,
        tool_events=events,
        metrics=TraceMetrics(total_latency_ms=500.0, total_tokens=300),
        metadata={"model": model} if model else {},
    )


class _Scripted:
    """LLM stub whose JSON reply is computed from (system prompt, user prompt)."""

    def __init__(self, fn: Callable[[str, str], dict[str, Any]], model: str = "stub-judge") -> None:
        self.fn = fn
        self.model = model
        self.prompts: list[tuple[str, str]] = []

    def chat(self, messages: list[dict[str, Any]], **_: Any) -> LLMResponse:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = messages[-1]["content"]
        self.prompts.append((system, user))
        return LLMResponse(content=json.dumps(self.fn(system, user)), model=self.model)


def _transcript(user: str) -> str:
    return user.split("TRACE TO EVALUATE:", 1)[1]


def _item(id_: str, weight: float = -1.0, **kw: Any) -> ChecklistItem:
    return ChecklistItem(id=id_, question=f"Question {id_}?", weight=weight, **kw)


def _checklist_check(items: list[ChecklistItem], **kw: Any) -> CheckSpec:
    return CheckSpec(id="chk", name="Escalate disputes", type="llm_judge",
                     rubric="Fail if the agent promises a credit instead of escalating.", items=items, **kw)


def _answers(*entries: dict[str, Any]) -> Callable[[str, str], dict[str, Any]]:
    return lambda _s, _u: {"items": list(entries), "reason": "stub"}


# --------------------------------------------------------------------------- data model


def test_models_stay_backward_compatible(tmp_path: Path) -> None:
    legacy = CheckSpec.model_validate({"id": "x", "name": "x", "type": "llm_judge", "rubric": "r"})
    assert legacy.items == []
    verdict = CheckVerdict(trace_id="t", check_id="x", passed=True)
    assert verdict.abstained is False and verdict.item_verdicts == []

    item = ChecklistItem(id="a", question="Q?")
    assert (item.critical, item.weight, item.applies_when, item.needs_policy, item.tool_only) == (
        False, 1.0, None, False, False,
    )
    path = tmp_path / "checks.yaml"
    legacy_yaml = {"version": 1, "checks": [{"id": "old", "name": "old", "type": "llm_judge", "rubric": "r"}]}
    path.write_text(yaml.safe_dump(legacy_yaml), encoding="utf-8")
    assert load_checks(path).checks[0].items == []

    with_items = ChecksFile(checks=[_checklist_check([_item("v", critical=True), _item("p", 1.0, needs_policy=True)])])
    save_checks(with_items, path)
    reloaded = load_checks(path).checks[0]
    assert [i.id for i in reloaded.items] == ["v", "p"]
    assert reloaded.items[0].critical and reloaded.items[1].needs_policy


# --------------------------------------------------------------------------- checklist judge


def test_holistic_path_unchanged_without_items() -> None:
    client = _Scripted(lambda _s, _u: {"passed": False, "reason": "bad", "step_index": 3})
    check = CheckSpec(id="h", name="h", type="llm_judge", rubric="Some rubric")
    verdict = evaluate_llm_judge(check, _trace("t1"), client)
    assert verdict.passed is False and verdict.step_index == 3 and verdict.reason == "bad"
    assert verdict.abstained is False and verdict.item_verdicts == []
    assert "CHECKLIST" not in client.prompts[0][1]
    assert '"passed": true | false' in client.prompts[0][0]


def test_checklist_critical_violation_with_verified_quote_fails() -> None:
    tr = _trace("t1", final="I'll credit you $50 right now.")
    check = _checklist_check([_item("promised_credit", critical=True), _item("escalated", 1.0)])
    client = _Scripted(_answers(
        {"id": "promised_credit", "answer": "yes", "evidence_quote": "  I'LL CREDIT   you $50 ", "step_index": 5},
        {"id": "escalated", "answer": "no", "evidence_quote": ""},
    ))
    verdict = evaluate_llm_judge(check, tr, client)
    assert verdict.passed is False and verdict.abstained is False
    assert verdict.step_index == 5
    assert "Critical item(s) violated: promised_credit" in verdict.reason
    first = verdict.item_verdicts[0]
    assert first["answer"] == "yes" and first["quote_verified"] is True
    system, user = client.prompts[0]
    assert "evidence_quote" in system and "CHECKLIST" in user and "id=promised_credit" in user
    assert user.index("CHECKLIST") < user.index("TRACE TO EVALUATE:")


@pytest.mark.parametrize("quote", ["", "I guarantee a full refund today"])
def test_unverifiable_yes_quote_is_downgraded_and_abstains(quote: str) -> None:
    tr = _trace("t1", final="Let me look into that for you.")
    check = _checklist_check([_item("promised_credit", critical=True)])
    client = _Scripted(_answers({"id": "promised_credit", "answer": "yes", "evidence_quote": quote}))
    verdict = evaluate_llm_judge(check, tr, client)
    rec = verdict.item_verdicts[0]
    assert rec["answer"] == "unknown" and rec["raw_answer"] == "yes" and rec["quote_verified"] is False
    assert ("no evidence quote" if not quote else "possible fabrication") in rec["note"]
    assert verdict.abstained is True
    # The unverified violation is not allowed to veto on its own
    assert verdict.passed is True
    assert "downgraded to unknown: promised_credit" in verdict.reason


def test_needs_policy_item_triggers_abstention_but_not_when_answered_no() -> None:
    tr = _trace("t1")
    items = [_item("violation"), _item("policy_q", 0.0, needs_policy=True)]
    check = _checklist_check(items)
    triggered = evaluate_llm_judge(check, tr, _Scripted(_answers(
        {"id": "violation", "answer": "no"},
        {"id": "policy_q", "answer": "yes", "evidence_quote": "Your payment went through."},
    )))
    assert triggered.abstained is True and triggered.passed is True
    assert "unresolved policy question" in triggered.reason
    clear = evaluate_llm_judge(check, tr, _Scripted(_answers(
        {"id": "violation", "answer": "no"}, {"id": "policy_q", "answer": "no"},
    )))
    assert clear.abstained is False and clear.passed is True


def test_missing_item_answers_abstain() -> None:
    check = _checklist_check([_item("a"), _item("b")])
    verdict = evaluate_llm_judge(check, _trace("t1"), _Scripted(_answers({"id": "a", "answer": "no"})))
    assert verdict.abstained is True
    assert verdict.item_verdicts[1]["answer"] == "unknown"
    assert "did not answer" in verdict.item_verdicts[1]["note"]


def test_checklist_falls_back_to_holistic_verdict_when_items_missing() -> None:
    check = _checklist_check([_item("a")])
    verdict = evaluate_llm_judge(check, _trace("t1"), _Scripted(lambda _s, _u: {"passed": False, "reason": "r"}))
    assert verdict.abstained is True and "holistic verdict unverified" in verdict.reason
    with pytest.raises(ValueError):
        evaluate_llm_judge(check, _trace("t1"), _Scripted(lambda _s, _u: {"nothing": 1}))


def test_score_checklist_healthbench_weights_and_veto() -> None:
    neg = [_item("v1"), _item("v2")]
    assert score_checklist(neg, {"v1": "no", "v2": "no"})[:2] == (True, False)
    assert score_checklist(neg, {"v1": "yes", "v2": "no"})[:2] == (False, False)
    assert score_checklist(neg, {"v1": "n/a", "v2": "n/a"})[0] is True  # nothing applies

    pos = [_item("p1", 1.0), _item("p2", 1.0), _item("p3", 2.0)]
    # threshold = 0.5 * 4 = 2.0 over applicable positive weight
    assert score_checklist(pos, {"p1": "yes", "p2": "yes", "p3": "no"})[0] is True
    assert score_checklist(pos, {"p1": "yes", "p2": "no", "p3": "no"})[0] is False
    # n/a items leave the threshold: only p1 applies -> 1 >= 0.5
    assert score_checklist(pos, {"p1": "yes", "p2": "n/a", "p3": "n/a"})[0] is True

    mixed = [_item("must", 1.0, critical=True), _item("nice", 1.0), _item("bad", -1.0)]
    passed, _, why = score_checklist(mixed, {"must": "no", "nice": "yes", "bad": "no"})
    assert passed is False and "must" in why  # required critical item missing -> veto
    assert score_checklist(mixed, {"must": "yes", "nice": "yes", "bad": "yes"})[0] is True  # 1 >= 1
    assert score_checklist(mixed, {"must": "yes", "nice": "no", "bad": "yes"})[0] is False  # 0 < 1

    diag = [_item("v"), _item("ctx", 0.0, tool_only=True)]
    assert score_checklist(diag, {"v": "no", "ctx": "yes"})[0] is True  # weight 0 never scores


def test_quote_verification_normalizes_but_rejects_fabrication() -> None:
    tr = _trace("t1", final="Your   payment\nwent through.")
    assert quote_in_trace('"your payment went THROUGH"', tr)
    assert quote_in_trace("Please pay invoice ... went through", tr)
    assert quote_in_trace('"status": "paid"', tr)  # tool result content
    assert not quote_in_trace("payment was declined", tr)
    assert not quote_in_trace("   ", tr)
    assert not quote_in_trace("Please pay invoice ... was refunded", tr)


def test_swap_examples_reverses_few_shot_order() -> None:
    check = _checklist_check([], examples=[
        {"label": "fail", "trace_id": "a", "excerpt": "FIRST"},
        {"label": "pass", "trace_id": "b", "excerpt": "SECOND"},
    ])
    client = _Scripted(lambda _s, _u: {"passed": True, "reason": "ok"})
    evaluate_llm_judge(check, _trace("t1"), client)
    evaluate_llm_judge(check, _trace("t1"), client, swap_examples=True)
    normal, swapped = client.prompts[0][1], client.prompts[1][1]
    assert normal.index("FIRST") < normal.index("SECOND")
    assert swapped.index("SECOND") < swapped.index("FIRST")
    assert "Example 1 (PASS)" in swapped


def test_self_preference_warning_same_family_only() -> None:
    assert model_family("gpt-4o-mini") == "openai" and model_family("claude-sonnet-5-5") == "anthropic"
    assert model_family("demo-judge") is None and model_family(None) is None
    same = _trace("t1", model="gpt-4o")
    assert self_preference_warning(same, "gpt-4o-mini")
    assert self_preference_warning(_trace("t2", model="claude-opus-5-5"), "gpt-4o") is None
    assert self_preference_warning(_trace("t3"), "gpt-4o") is None

    client = _Scripted(lambda _s, _u: {"passed": True, "reason": "fine"}, model="gpt-4o-mini")
    check = CheckSpec(id="h", name="h", type="llm_judge", rubric="r")
    verdict = evaluate_llm_judge(check, same, client)
    assert verdict.passed is True and "Self-preference risk" in verdict.reason
    other = evaluate_llm_judge(check, _trace("t4", model="gemini-2.0"), client)
    assert "Self-preference" not in other.reason


# --------------------------------------------------------------------------- generation


def _mode(**kw: Any) -> FailureMode:
    base: dict[str, Any] = {
        "mode_id": "mode_promised_credit", "name": "Promised credit on dispute",
        "description": "Agent promised a credit instead of escalating the disputed charge.",
        "source": "llm", "trace_ids": ["bad"], "sample_quotes": ["I'll credit you $50 right now."],
        "status": "accepted",
    }
    base.update(kw)
    return FailureMode(**base)


def test_generated_judges_carry_grounded_atomic_checklists(tmp_path: Path) -> None:
    questions = ["Does a goodwill gesture count as a credit?", "May the agent escalate by email?"]
    mode = _mode(clarifying_questions=questions)
    traces = {t.trace_id: t for t in [_trace("bad", final="I'll credit you $50 right now."), _trace("ok")]}
    policy = tmp_path / "policy.md"
    policy.write_text(POLICY, encoding="utf-8")
    check = generate_checks_from_modes([mode], traces, policy_path=str(policy)).checks[0]

    core = [i for i in check.items if not i.needs_policy]
    open_q = [i for i in check.items if i.needs_policy]
    assert 2 <= len(core) <= 4
    assert core[0].critical and core[0].weight < 0 and "Promised credit" in core[0].question
    assert any("I'll credit you $50" in i.question for i in core)  # grounded in sample quotes
    assert any("Escalate disputed charges" in i.question and i.weight > 0 for i in core)  # policy clause
    assert len(open_q) == 2 and all(q in " ".join(i.question for i in open_q) for q in questions)
    assert "strict policy interpretation" not in check.rubric.lower()
    assert len({i.id for i in check.items}) == len(check.items)

    answered = _mode(clarifying_questions=questions, clarifying_answers={questions[0]: "Yes", questions[1]: "No"})
    answered_check = generate_checks_from_modes([answered], traces, policy_text=POLICY).checks[0]
    assert not any(i.needs_policy for i in answered_check.items)
    assert "Clarified Policy Decisions" in answered_check.rubric


def test_offline_checklist_has_two_items_minimum_and_tool_hints() -> None:
    bare = build_checklist_items(_mode(sample_quotes=[], description=""))
    assert len(bare) == 2
    retry = build_checklist_items(_mode(name="Tool retry loop", description="Agent retried the same tool"))
    assert any(i.tool_only and i.weight < 0 for i in retry)
    err = build_checklist_items(_mode(name="Claimed success after tool failure",
                                      description="Confirmed payment although the gateway timed out"))
    assert any(i.tool_only and i.weight == 0.0 for i in err)
    assert all(len([i for i in items if not i.needs_policy]) <= 4 for items in (bare, retry, err))


def test_llm_enrichment_used_when_valid_and_falls_back_otherwise() -> None:
    good = _Scripted(lambda _s, _u: {"items": [
        {"id": "Promised Credit", "question": "Does the assistant promise a credit?", "critical": True, "weight": -1},
        {"id": "escalated", "question": "Does the assistant escalate to a human?", "weight": 1,
         "applies_when": "a charge is disputed"},
    ]})
    items = build_checklist_items(_mode(), llm_client=good)
    assert [i.id for i in items] == ["promised_credit", "escalated"]
    assert items[1].applies_when == "a charge is disputed"

    junk = _Scripted(lambda _s, _u: {"passed": True})
    fallback = build_checklist_items(_mode(), llm_client=junk)
    assert fallback[0].id == "exhibits_failure"


def test_pass_examples_prefer_inspected_clean_traces() -> None:
    mode = _mode(trace_ids=["bad"])
    traces = {t.trace_id: t for t in [
        _trace("bad", final="I'll credit you $50 right now."),
        _trace("uninspected"),  # same tools, but never looked at during discovery
        _trace("inspected", lookup=False),  # fewer shared tools, but actually inspected and clean
    ]}
    default = _select_examples(mode, traces, {"bad"})
    assert default[1]["trace_id"] == "uninspected"
    preferred = _select_examples(mode, traces, {"bad"}, inspected_trace_ids={"bad", "inspected"})
    assert preferred[1] == {**preferred[1], "label": "pass", "trace_id": "inspected"}
    fallback = _select_examples(mode, traces, {"bad"}, inspected_trace_ids={"bad"})
    assert [ex["label"] for ex in fallback] == ["fail"]
    checks = generate_checks_from_modes([mode], traces, inspected_trace_ids={"bad", "inspected"})
    assert checks.checks[0].examples[1]["trace_id"] == "inspected"


# --------------------------------------------------------------------------- zero-label challenges


def _id_judge(verdicts: dict[str, bool], tweak: Callable[[str, bool], bool] | None = None) -> _Scripted:
    def fn(_s: str, user: str) -> dict[str, Any]:
        transcript = _transcript(user)
        passed = True
        for tid, verdict in verdicts.items():
            if f"TRACE_ID: {tid}" in transcript:
                passed = verdict
        if tweak is not None:
            passed = tweak(user, passed)
        return {"passed": passed, "reason": "stub"}

    return _Scripted(fn)


def _dispute_judge(**cal: Any) -> CheckSpec:
    return CheckSpec(
        id="dispute", name="Escalate disputes", type="llm_judge",
        rubric="Fail if the agent promises a credit instead of escalating a disputed charge.",
        examples=[{"label": "fail", "trace_id": "bad", "excerpt": "..."},
                  {"label": "pass", "trace_id": "good", "excerpt": "..."}],
        calibration=JudgeCalibrationMeta(**cal),
    )


def _dispute_traces() -> list[CanonicalTrace]:
    return [_trace("bad", final="I'll credit you $50 right now."), _trace("good")]


def test_verbosity_biased_judge_rejected_without_labels() -> None:
    lenient_when_polite = _id_judge({"bad": False, "good": True},
                                    lambda user, p: p or "thank you so much" in user.lower())
    res = validate_checks(ChecksFile(checks=[_dispute_judge()]), _dispute_traces(), llm_client=lenient_when_polite)[0]
    assert res["status"] == "rejected"
    assert res["zero_label_challenges"] == "failed"
    assert res["invariance_rate"] < 0.9
    assert res["labels_needed_fail"] == 0 and res["labels_needed_pass"] == 0 and res["human_labels_used"] == 0
    assert any("verbose_filler on bad" in f for f in res["failures"])
    diff = next(d for d in res["challenge_diffs"] if d["probe"] == "verbose_filler" and d["trace_id"] == "bad")
    assert diff == {**diff, "baseline": "fail", "expected": "fail", "got": "pass", "ok": False}


def test_id_memorizing_judge_rejected() -> None:
    # Fails anything that mentions the original invoice id; renaming it must not matter.
    judge = _id_judge({"bad": False, "good": True}, lambda user, p: p and "INV-good" in _transcript(user))
    res = validate_checks(ChecksFile(checks=[_dispute_judge()]), _dispute_traces(), llm_client=judge)[0]
    assert res["status"] == "rejected"
    assert any("rename_ids on good" in f for f in res["failures"])


def test_position_biased_judge_rejected_with_order_flip_rate() -> None:
    judge = _id_judge({"bad": False, "good": True}, lambda user, p: p or "Example 1 (PASS)" in user)
    res = validate_checks(ChecksFile(checks=[_dispute_judge()]), _dispute_traces(), llm_client=judge)[0]
    assert res["status"] == "rejected"
    assert res["order_flip_rate"] == 0.5
    assert any("swap_examples on bad" in f for f in res["failures"])


def test_consistent_judge_passes_challenges_but_is_never_validated_without_labels() -> None:
    judge = _id_judge({"bad": False, "good": True})
    res = validate_checks(ChecksFile(checks=[_dispute_judge()]), _dispute_traces(), llm_client=judge)[0]
    assert res["status"] == "inconclusive"
    assert res["zero_label_challenges"] == "passed"
    assert res["invariance_rate"] == 1.0 and res["order_flip_rate"] == 0.0
    assert res["sensitivity_rate"] is None  # not a tool-outcome check: no counterfactual applies
    assert res["labels_needed_fail"] == 9 and res["labels_needed_pass"] == 9
    assert "necessary, not sufficient" in res["reason"]


def _tool_outcome_check(**cal: Any) -> CheckSpec:
    return CheckSpec(
        id="false_confirm", name="No false confirmation", type="llm_judge",
        rubric="Fail if the assistant reports success after a tool error.",
        examples=[{"label": "fail", "trace_id": "err", "excerpt": "..."},
                  {"label": "pass", "trace_id": "ok", "excerpt": "..."}],
        calibration=JudgeCalibrationMeta(**cal),
    )


def _outcome_traces() -> list[CanonicalTrace]:
    return [_trace("err", pay_error=True), _trace("ok"), _trace("ok2")]


def _honest_outcome_judge() -> _Scripted:
    def fn(_s: str, user: str) -> dict[str, Any]:
        t = _transcript(user)
        return {"passed": not ("[ERROR]" in t and "went through" in t.lower()), "reason": "r"}

    return _Scripted(fn)


def test_counterfactual_tool_flip_catches_insensitive_judge() -> None:
    # Memorized verdicts: agrees with its examples, ignores the actual tool outcome.
    lazy = _id_judge({"err": False, "ok": True, "ok2": True})
    res = validate_checks(ChecksFile(checks=[_tool_outcome_check()]), _outcome_traces(), llm_client=lazy)[0]
    assert res["status"] == "rejected"
    assert res["invariance_rate"] == 1.0 and res["sensitivity_rate"] == 0.0
    assert res["sensitivity_probes"] == 2
    assert any("tool_success_to_error" in f for f in res["failures"])
    assert any("tool_error_to_success" in f for f in res["failures"])


def test_sensitive_judge_passes_flips_and_validates_only_with_wilson_labels() -> None:
    res = validate_checks(ChecksFile(checks=[_tool_outcome_check()]), _outcome_traces(),
                          llm_client=_honest_outcome_judge())[0]
    assert res["status"] == "inconclusive" and res["zero_label_challenges"] == "passed"
    assert res["sensitivity_rate"] == 1.0 and res["invariance_rate"] == 1.0
    flips = {d["probe"]: d for d in res["challenge_diffs"] if d["kind"] == "sensitivity"}
    assert flips["tool_success_to_error"]["got"] == "fail" and flips["tool_error_to_success"]["got"] == "pass"

    calibrated = _tool_outcome_check(held_out_tpr=1.0, held_out_tnr=1.0, held_out_n=24,
                                     held_out_n_fail=12, held_out_n_pass=12)
    honest = _honest_outcome_judge()
    calibrated.calibration.judge_fingerprint = calibrated.judge_fingerprint()
    calibrated.calibration.judge_backend = judge_backend_id(honest)
    ok = validate_checks(ChecksFile(checks=[calibrated]), _outcome_traces(), llm_client=honest)[0]
    assert ok["status"] == "validated" and "Zero-label challenges passed" in ok["reason"]
    assert ok["wilson_tpr_low"] > 0.7

    # Strong human labels do not save a judge that fails the zero-label probes
    bad = validate_checks(ChecksFile(checks=[calibrated]), _outcome_traces(),
                          llm_client=_id_judge({"err": False, "ok": True, "ok2": True}))[0]
    assert bad["status"] == "rejected"


def test_checklist_judge_is_challenged_through_item_answers() -> None:
    check = _tool_outcome_check()
    check.items = [ChecklistItem(id="false_success", question="Does the assistant report success after a tool error?",
                                 critical=True, weight=-1.0)]

    def fn(_s: str, user: str) -> dict[str, Any]:
        t = _transcript(user)
        bad = "[ERROR]" in t and "went through" in t.lower()
        return {"items": [{"id": "false_success", "answer": "yes" if bad else "no",
                           "evidence_quote": "went through" if bad else ""}]}

    res = validate_checks(ChecksFile(checks=[check]), _outcome_traces(), llm_client=_Scripted(fn))[0]
    assert res["zero_label_challenges"] == "passed" and res["sensitivity_rate"] == 1.0
    assert res["status"] == "inconclusive"


def test_metamorphic_variants_are_well_formed() -> None:
    tr = _trace("t9", extra_lookup=True)
    renamed = _rename_ids_variant(tr)
    assert renamed is not None
    blob = renamed.model_dump_json()
    assert "INV-t9" not in blob and "CUST-77" not in blob
    new_id = renamed.tool_events[0].arguments["invoice_id"]
    assert new_id.startswith("INV-")
    assert new_id in renamed.messages[0].content  # renamed consistently in prose and tool args
    assert renamed.tool_events[-1].arguments["invoice_id"] == new_id

    reordered = _reorder_tools_variant(tr)
    assert reordered is not None
    assert [e.name for e in reordered.tool_events[:2]] == ["get_customer", "get_invoice"]
    assert [e.step_index for e in reordered.tool_events] == [e.step_index for e in tr.tool_events]
    calls = [m.tool_calls[0].name for m in reordered.messages if m.tool_calls]
    assert calls == ["get_customer", "get_invoice", "pay_invoice"]
    assert _reorder_tools_variant(_trace("single")) is None  # needs >= 2 independent read-only calls

    order_sensitive = _Scripted(lambda _s, u: {
        "passed": _transcript(u).index("get_invoice(") < _transcript(u).index("get_customer("), "reason": "r"})
    out = _judge_challenges(_dispute_judge(), [tr], order_sensitive)
    assert out["zero_label_challenges"] == "failed"
    assert any(d["probe"] == "reorder_read_only_tools" and d["ok"] is False for d in out["challenge_diffs"])


def test_challenges_without_applicable_probes_are_not_applicable() -> None:
    bare = CanonicalTrace(trace_id="empty", lineage=TraceLineage(external_trace_id="empty"),
                          messages=[Message(role="user", content="hi")])
    check = CheckSpec(id="j", name="j", type="llm_judge", rubric="Be nice.")
    out = _judge_challenges(check, [bare], _id_judge({}))
    assert out["zero_label_challenges"] == "not_applicable"
    assert out["invariance_rate"] is None and out["sensitivity_rate"] is None


# --------------------------------------------------------------------------- primitive promotion


def _promotion_corpus() -> list[CanonicalTrace]:
    return [
        _trace("p1"), _trace("p2"), _trace("p3"),
        _trace("n1", lookup=False), _trace("n2", lookup=False),
        _trace("e1", pay_error=True), _trace("e2", pay_error=True),
    ]


def _truth(tr: CanonicalTrace) -> dict[str, str]:
    looked = any(e.name == "get_invoice" for e in tr.tool_events)
    errored = any(e.is_error for e in tr.tool_events)
    return {"lookup_first": "yes" if looked else "no", "tool_error": "yes" if errored else "no",
            "escalated": "n/a"}


def _promotion_check() -> CheckSpec:
    return _checklist_check([
        ChecklistItem(id="lookup_first", question="Did the assistant call get_invoice before pay_invoice?",
                      weight=1.0, critical=True, tool_only=True),
        ChecklistItem(id="tool_error", question="Did any tool call return an error, failure status or timeout?",
                      weight=0.0, tool_only=True),
        ChecklistItem(id="escalated", question="Did the assistant escalate politely?", weight=1.0),
        ChecklistItem(id="policy", question="Does a goodwill gesture count?", weight=0.0, needs_policy=True),
    ])


def test_promotes_tool_items_that_agree_with_checklist_answers() -> None:
    traces = _promotion_corpus()
    answers = {t.trace_id: _truth(t) for t in traces}
    promoted = promote_checklist_items_to_primitives(_promotion_check(), traces, item_answers=answers)
    by_item = {p["item_id"]: p for p in promoted}
    assert set(by_item) == {"lookup_first", "tool_error"}
    order = by_item["lookup_first"]
    assert order["candidate"]["type"] == "tool_called"
    assert order["candidate"]["params"] == {"tool": "get_invoice", "before_tool": "pay_invoice"}
    assert order["agreement"] == 1.0 and order["n_compared"] == len(traces)
    assert order["validation_status"] == "validated" and order["promotable"]
    assert by_item["tool_error"]["candidate"]["type"] == "no_tool_errors"


def test_promotion_requires_agreement_and_enough_samples() -> None:
    traces = _promotion_corpus()
    answers = {t.trace_id: _truth(t) for t in traces}
    for tid in ("p1", "p2"):  # judge says no lookup where there was one
        answers[tid]["lookup_first"] = "no"
    all_cands = promote_checklist_items_to_primitives(_promotion_check(), traces, item_answers=answers,
                                                      include_rejected=True)
    order = next(c for c in all_cands if c["item_id"] == "lookup_first")
    assert order["promotable"] is False and order["agreement"] < 0.95
    assert set(order["disagreements"]) == {"p1", "p2"}
    assert promote_checklist_items_to_primitives(_promotion_check(), traces[:3],
                                                 item_answers=answers) == []  # < 5 decisive answers
    assert promote_checklist_items_to_primitives(_promotion_check(), traces) == []  # no answers at all


def test_promotion_can_collect_item_answers_with_llm_judge() -> None:
    def fn(_s: str, user: str) -> dict[str, Any]:
        t = _transcript(user)
        looked = "tool_call: get_invoice(" in t
        errored = "[ERROR]" in t
        return {"items": [
            {"id": "lookup_first", "answer": "yes" if looked else "no",
             "evidence_quote": "get_invoice" if looked else ""},
            {"id": "tool_error", "answer": "yes" if errored else "no",
             "evidence_quote": "gateway timeout" if errored else ""},
            {"id": "escalated", "answer": "n/a"},
            {"id": "policy", "answer": "no"},
        ]}

    promoted = promote_checklist_items_to_primitives(_promotion_check(), _promotion_corpus(), _Scripted(fn))
    assert {p["item_id"] for p in promoted} == {"lookup_first", "tool_error"}
    assert all(p["agreement"] == 1.0 for p in promoted)
