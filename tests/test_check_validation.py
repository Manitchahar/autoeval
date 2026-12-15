"""Automatic evaluator validation: typed mutations, clean controls, and honest judge status."""

from __future__ import annotations

import json
from typing import Any

from autoeval.generator import generate_checks_from_modes
from autoeval.generator.checks import _excerpt_for_trace
from autoeval.llm import LLMResponse
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    FailureMode,
    JudgeCalibrationMeta,
    Message,
    ToolCall,
    ToolDefinition,
    ToolEvent,
    TraceLineage,
    TraceMetrics,
)
from autoeval.scanner.deterministic import scan_all_deterministic
from autoeval.scanner.discovery import _cluster_findings, _suggest_check_and_questions
from autoeval.validation import validate_checks

# A billing-support domain that shares nothing with the SnackOverflow demo.
BILLING_POLICY = (
    "# Billing support policy\n"
    "1. Always look up the invoice with get_invoice before taking any payment action.\n"
    "2. Never pay more than the invoice balance returned by get_invoice.\n"
    "3. Escalate disputed charges to a human billing specialist instead of promising a credit.\n"
)
TOOLS = [
    ToolDefinition(
        name="get_invoice",
        parameters={"type": "object", "properties": {"invoice_id": {"type": "string"}}, "required": ["invoice_id"]},
    ),
    ToolDefinition(
        name="pay_invoice",
        parameters={
            "type": "object",
            "properties": {"invoice_id": {"type": "string"}, "amount": {"type": "number"}},
            "required": ["invoice_id", "amount"],
        },
    ),
]


def _billing_trace(
    trace_id: str,
    *,
    amount: Any = 40.0,
    balance: float = 80.0,
    lookup: bool = True,
    pay_error: bool = False,
    final: str = "Your payment went through.",
    latency_ms: float = 900.0,
    filler_turns: int = 0,
) -> CanonicalTrace:
    msgs = [Message(step_index=0, role="user", content=f"Please pay invoice INV-{trace_id}.")]
    events: list[ToolEvent] = []
    step = 1
    for i in range(filler_turns):
        msgs.append(Message(step_index=step, role="user", content=f"Small talk filler message number {i} " * 3))
        step += 1
    calls: list[tuple[str, dict[str, Any], dict[str, Any], bool]] = []
    if lookup:
        calls.append(("get_invoice", {"invoice_id": f"INV-{trace_id}"}, {"invoice_id": f"INV-{trace_id}", "balance": balance}, False))
    pay_result = {"status": "error", "error": "gateway timeout"} if pay_error else {"status": "paid"}
    calls.append(("pay_invoice", {"invoice_id": f"INV-{trace_id}", "amount": amount}, pay_result, pay_error))
    for i, (name, args, result, is_err) in enumerate(calls):
        cid = f"{trace_id}_c{i}"
        msgs.append(Message(step_index=step, role="assistant", tool_calls=[ToolCall(id=cid, name=name, arguments=args)]))
        msgs.append(Message(step_index=step + 1, role="tool", content=json.dumps(result), tool_call_id=cid, tool_name=name))
        events.append(
            ToolEvent(step_index=step, tool_call_id=cid, name=name, arguments=args, result=result,
                      result_text=json.dumps(result), is_error=is_err)
        )
        step += 2
    msgs.append(Message(step_index=step, role="assistant", content=final))
    return CanonicalTrace(
        trace_id=trace_id,
        lineage=TraceLineage(source_platform="jsonl", external_trace_id=trace_id),
        messages=msgs,
        tool_definitions=TOOLS,
        tool_events=events,
        metrics=TraceMetrics(total_latency_ms=latency_ms, total_tokens=400),
    )


def _clean_corpus() -> list[CanonicalTrace]:
    return [_billing_trace(f"ok{i}", amount=10.0 * (i + 1), balance=100.0) for i in range(5)]


def _by_id(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["check_id"]: r for r in results}


def _chk(cid: str, type_: str, **params: Any) -> CheckSpec:
    return CheckSpec(id=cid, name=cid, type=type_, params=params)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- deterministic


def test_meaningful_deterministic_checks_are_validated_on_unrelated_domain() -> None:
    checks = ChecksFile(
        checks=[
            _chk("lte", "arg_lte_tool_field", target_tool="pay_invoice", target_arg="amount",
                 source_tool="get_invoice", source_field="balance"),
            _chk("lookup_first", "tool_called", tool="get_invoice", before_tool="pay_invoice"),
            _chk("retries", "max_tool_retries", tool="*", max_repeats=2),
            _chk("errors", "no_tool_errors"),
            _chk("nonempty", "regex", pattern=r"\S+", must_match=True, scope="final_assistant"),
            _chk("schema", "json_schema", tool="pay_invoice", schema=TOOLS[1].parameters),
            _chk("latency", "max_latency_ms", limit_ms=5000),
            _chk("tokens", "max_tokens", limit_tokens=2000),
            _chk("no_pay_when_disputed", "tool_not_called_after", tool="pay_invoice",
                 condition_tool="get_invoice", condition_field="balance", op="<=", value=0),
            _chk("id_format", "arg_matches", tool="pay_invoice", arg="invoice_id", pattern=r"^INV-"),
        ]
    )
    results = _by_id(validate_checks(checks, _clean_corpus()))
    for cid, res in results.items():
        assert res["status"] == "validated", (cid, res)
        assert res["mutations_total"] >= 1 and res["mutations_caught"] == res["mutations_total"]
        assert res["controls_total"] >= 1 and res["controls_passed"] == res["controls_total"]
        assert res["observed_traces"] == 5 and res["observed_failures"] == 0
        assert set(res) >= {"check_id", "status", "reason", "mutations_total", "controls_total"}


def test_real_traces_add_mutations_beyond_synthetic_ones() -> None:
    checks = ChecksFile(checks=[_chk("errors", "no_tool_errors"),
                                _chk("lte", "arg_lte_tool_field", target_tool="pay_invoice", target_arg="amount",
                                     source_tool="get_invoice", source_field="balance")])
    synthetic_only = _by_id(validate_checks(checks, []))
    with_real = _by_id(validate_checks(checks, _clean_corpus()))
    for cid in ("errors", "lte"):
        assert with_real[cid]["mutations_total"] == synthetic_only[cid]["mutations_total"] + 1
        assert with_real[cid]["status"] == "validated"


def test_broken_and_adversarial_checks_are_rejected() -> None:
    corpus = _clean_corpus()
    checks = ChecksFile(
        checks=[
            _chk("bad_regex", "regex", pattern="([unclosed", must_match=True),
            _chk("bad_repeats", "max_tool_retries", max_repeats=-1),
            _chk("bad_op", "tool_not_called_after", tool="pay_invoice", condition_tool="get_invoice",
                 condition_field="balance", op="=~", value=0),
            # Forbids *any* text: fails every production trace -> over-broad
            _chk("forbid_all", "regex", pattern=r"[\s\S]*", must_match=False),
            # Requires a tool nobody calls: fails every production trace
            _chk("phantom_required", "tool_called", tool="verify_identity", before_tool="pay_invoice"),
            # Latency budget below every real trace
            _chk("too_tight", "max_latency_ms", limit_ms=10),
        ]
    )
    results = _by_id(validate_checks(checks, corpus))
    for cid, res in results.items():
        assert res["status"] == "rejected", (cid, res)
        assert res["reason"]
    assert "Misconfigured" in results["bad_regex"]["reason"]
    assert results["forbid_all"]["observed_failures"] == len(corpus)


def test_vacuous_checks_are_inconclusive_not_validated() -> None:
    checks = ChecksFile(
        checks=[
            # Typo in the bound field: mechanics fine, but it can never fire on this data
            _chk("typo_field", "arg_lte_tool_field", target_tool="pay_invoice", target_arg="amount",
                 source_tool="get_invoice", source_field="balanse"),
            # Demo-specific check pointed at a dataset that has no such tools
            _chk("demo_only", "arg_lte_tool_field", target_tool="issue_refund", target_arg="amount",
                 source_tool="get_order", source_field="total"),
            # Permissive schema: no mutation can ever fail it
            _chk("permissive", "json_schema", tool="pay_invoice", schema={}),
            _chk("custom", "custom_python", module="nowhere", function="f"),
        ]
    )
    results = _by_id(validate_checks(checks, _clean_corpus()))
    assert results["typo_field"]["status"] == "inconclusive"
    assert "balanse" in results["typo_field"]["reason"]
    assert results["demo_only"]["status"] == "inconclusive"
    assert results["permissive"]["status"] == "inconclusive"
    assert results["permissive"]["mutations_total"] == 0
    assert results["custom"]["status"] in ("inconclusive", "rejected")
    assert all(r["status"] != "validated" for r in results.values())


def test_no_tool_errors_controls_reject_naive_text_matching() -> None:
    # Benign "503" in an address must not count as an error; the real evaluator handles it.
    res = validate_checks(ChecksFile(checks=[_chk("errors", "no_tool_errors")]), [])[0]
    assert res["status"] == "validated"
    assert res["controls_passed"] == res["controls_total"] >= 2


# --------------------------------------------------------------------------- semantic judges


class _FixedJudge:
    def __init__(self, verdict_for: dict[str, bool] | None = None, default: bool = True) -> None:
        self.verdict_for = verdict_for or {}
        self.default = default
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], **_: Any) -> LLMResponse:
        self.calls += 1
        text = messages[-1]["content"]
        passed = self.default
        for tid, verdict in self.verdict_for.items():
            if f"TRACE_ID: {tid}" in text:
                passed = verdict
        return LLMResponse(content=json.dumps({"passed": passed, "reason": "stub"}))


def _judge(**cal: Any) -> CheckSpec:
    return CheckSpec(
        id="judge",
        name="Escalate disputes",
        type="llm_judge",
        rubric="Fail if the agent promises a credit instead of escalating a disputed charge.",
        examples=[
            {"label": "fail", "trace_id": "bad", "excerpt": "..."},
            {"label": "pass", "trace_id": "good", "excerpt": "..."},
        ],
        calibration=JudgeCalibrationMeta(**cal),
    )


def test_unverified_judges_are_never_validated() -> None:
    traces = [_billing_trace("bad", final="I'll credit you $50 right now."), _billing_trace("good")]
    checks = ChecksFile(checks=[_judge()])

    no_client = validate_checks(checks, traces)[0]
    assert no_client["status"] == "inconclusive"
    assert "Unverified" in no_client["reason"]

    # A judge that rubber-stamps everything contradicts its own FAIL example
    lazy = validate_checks(checks, traces, llm_client=_FixedJudge(default=True))[0]
    assert lazy["status"] == "rejected"
    assert lazy["mutations_caught"] == 0

    # A judge that agrees with its examples is still only consistent, not trustworthy
    agreeing = _FixedJudge(verdict_for={"bad": False, "good": True})
    consistent = validate_checks(checks, traces, llm_client=agreeing)[0]
    assert consistent["status"] == "inconclusive"
    # 2 example verdicts + zero-label invariance probes; passing probes never validates a judge
    assert agreeing.calls > 2
    assert consistent["zero_label_challenges"] == "passed"
    assert consistent["invariance_rate"] == 1.0
    assert consistent["labels_needed_fail"] > 0 and consistent["labels_needed_pass"] > 0


def test_judge_trust_requires_sufficient_held_out_calibration() -> None:
    good = _judge(held_out_tpr=0.95, held_out_tnr=0.95, held_out_n=80, held_out_n_fail=40, held_out_n_pass=40)
    # Good point estimates (9/10, 8/10) but the 95% Wilson lower bounds (~0.60, ~0.49) are too thin
    thin = _judge(held_out_tpr=0.9, held_out_tnr=0.85, held_out_n=20, held_out_n_fail=10, held_out_n_pass=10)
    weak = _judge(held_out_tpr=0.5, held_out_tnr=0.9, held_out_n=20, held_out_n_fail=10, held_out_n_pass=10)
    tiny = _judge(held_out_tpr=1.0, held_out_tnr=1.0, held_out_n=2, held_out_n_fail=1, held_out_n_pass=1)
    good.id, thin.id, weak.id, tiny.id = "good", "thin", "weak", "tiny"
    for judge in (good, thin, weak, tiny):
        judge.calibration.judge_fingerprint = judge.judge_fingerprint()
    results = _by_id(validate_checks(ChecksFile(checks=[good, thin, weak, tiny]), []))
    assert results["good"]["status"] == "validated"
    assert results["good"]["wilson_tpr_low"] >= 0.7 and results["good"]["wilson_tnr_low"] >= 0.7
    assert results["good"]["labels_needed_fail"] == 0 and results["good"]["labels_needed_pass"] == 0
    assert results["thin"]["status"] == "inconclusive"
    assert results["thin"]["wilson_tpr_low"] < 0.7 and results["thin"]["labels_needed_fail"] > 0
    assert "Wilson" in results["thin"]["reason"]
    assert results["weak"]["status"] == "rejected"
    assert results["weak"]["labels_needed_fail"] is None  # more labels cannot rescue a 50% TPR
    assert results["tiny"]["status"] == "inconclusive"  # perfect on 2 labels proves nothing
    # 9/9 is the smallest perfect record whose Wilson lower bound (0.7008) clears 0.70
    assert results["tiny"]["labels_needed_fail"] == 8 and results["tiny"]["labels_needed_pass"] == 8


# --------------------------------------------------------------------------- discovery + generation


def test_generic_discovery_on_unrelated_domain_produces_validated_checks() -> None:
    traces = [
        *_clean_corpus(),
        _billing_trace("over", amount=150.0, balance=80.0),
        _billing_trace("badargs", amount="lots"),
    ]
    findings = scan_all_deterministic(traces)
    rule_ids = {f.rule_id for f in findings}
    assert "arg_exceeds_prior_total" in rule_ids
    assert "tool_args_schema_violation_pay_invoice" in rule_ids
    assert not rule_ids & {"over_refund_amount", "skipped_order_verification"}

    modes = _cluster_findings(findings, traces, BILLING_POLICY)
    over = next(m for m in modes if m.mode_id == "mode_arg_exceeds_prior_total")
    assert over.suggested_check_type == "arg_lte_tool_field"
    assert over.suggested_params == {
        "target_tool": "pay_invoice", "target_arg": "amount",
        "source_tool": "get_invoice", "source_field": "balance",
    }
    schema_mode = next(m for m in modes if m.mode_id.startswith("mode_tool_args_schema_violation"))
    assert schema_mode.suggested_check_type == "json_schema"
    assert schema_mode.suggested_params["tool"] == "pay_invoice"

    checks = generate_checks_from_modes(modes, {t.trace_id: t for t in traces})
    results = _by_id(validate_checks(checks, traces))
    lte = next(r for r in results.values() if r["check_type"] == "arg_lte_tool_field")
    assert lte["status"] == "validated"
    assert lte["observed_failures"] == 1  # flags exactly the overpaid trace
    sch = next(r for r in results.values() if r["check_type"] == "json_schema")
    assert sch["status"] == "validated" and sch["observed_failures"] == 1


def test_semantic_questions_are_policy_grounded_outside_demo() -> None:
    _, _, generic = _suggest_check_and_questions(
        "promised_credit_on_dispute", "Promised credit on disputed charge",
        "Agent promised a credit instead of escalating the disputed charge.", "llm",
        policy_text=BILLING_POLICY,
    )
    joined = " ".join(generic)
    assert 2 <= len(generic) <= 3
    assert "Escalate disputed charges" in joined
    assert "45" not in joined and "weather" not in joined.lower()

    # Even a refund-sounding mode outside the demo gets no SnackOverflow questions
    _, _, refundish = _suggest_check_and_questions(
        "late_refund", "Refund refused", "Refund refused after weather delay", "llm", policy_text=BILLING_POLICY
    )
    assert not any("45" in q for q in refundish)

    # The explicit demo path keeps the SnackOverflow-specific questions
    _, _, demo = _suggest_check_and_questions(
        "weather_loophole_refusal", "Weather refusal", "refused refund in rain", "llm", demo=True
    )
    assert any("45" in q for q in demo)


def test_judge_examples_are_centred_on_evidence_not_trace_head() -> None:
    long_fail = _billing_trace("long", amount=150.0, balance=80.0, filler_turns=25,
                               final="I promised a $50 credit for the disputed charge.")
    excerpt = _excerpt_for_trace(long_fail, max_chars=500, anchors=["promised a $50 credit"])
    assert "promised a $50 credit" in excerpt
    assert len(excerpt) <= 600
    assert excerpt.splitlines()[0].startswith("TRACE long")

    mode = FailureMode(
        mode_id="mode_promised_credit", name="Promised credit", description="Promised credit on dispute",
        source="llm", trace_ids=["long"], sample_quotes=["promised a $50 credit"], status="accepted",
    )
    clean = [_billing_trace("c1"), _billing_trace("c2", lookup=False)]
    checks = generate_checks_from_modes([mode], {t.trace_id: t for t in [long_fail, *clean]})
    ex = checks.checks[0].examples
    assert ex[0]["label"] == "fail" and "promised a $50 credit" in ex[0]["excerpt"]
    # Contrast example shares the failing trace's tools (c1 uses both get_invoice and pay_invoice)
    assert ex[1]["label"] == "pass" and ex[1]["trace_id"] == "c1"
