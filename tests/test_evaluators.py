"""Tests for all YAML evaluator primitives, binary LLM judge, and runner."""

from __future__ import annotations

from pathlib import Path

from autoeval.evaluators import (
    evaluate_llm_judge,
    evaluate_primitive,
    evaluate_trace,
    format_trace_for_judge,
    run_evals,
)
from autoeval.llm import DemoLLMClient, judge_backend_id
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    JudgeCalibrationMeta,
    Message,
    RegressionCase,
    RegressionSet,
    ToolCall,
    ToolEvent,
    TraceLineage,
    TraceMetrics,
)
from autoeval.redaction import redact_trace
from autoeval.store import AutoEvalStore


def custom_check_helper(trace: CanonicalTrace) -> tuple[bool, str]:
    """Local helper used to test explicit custom_python escape hatch."""
    return (len(trace.messages) >= 2, "Trace has at least 2 messages")


def _trace(
    trace_id: str = "t1",
    *,
    messages: list[Message] | None = None,
    tool_events: list[ToolEvent] | None = None,
    latency_ms: float = 500.0,
    total_tokens: int = 250,
) -> CanonicalTrace:
    tr = CanonicalTrace(
        trace_id=trace_id,
        lineage=TraceLineage(source_platform="demo", external_trace_id=trace_id),
        messages=messages or [],
        tool_events=tool_events or [],
        metrics=TraceMetrics(total_latency_ms=latency_ms, total_tokens=total_tokens),
    )
    return redact_trace(tr)


def test_primitive_tool_called() -> None:
    tr = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="get_order", arguments={"order_id": "ORD-1"}),
            ToolEvent(step_index=2, name="issue_refund", arguments={"order_id": "ORD-1", "amount": 20}),
        ]
    )
    chk_ok = CheckSpec(id="c1", name="c1", type="tool_called", params={"tool": "get_order", "before_tool": "issue_refund"})
    assert evaluate_primitive(chk_ok, tr).passed is True

    chk_min = CheckSpec(id="c2", name="c2", type="tool_called", params={"tool": "get_order", "min_count": 2})
    assert evaluate_primitive(chk_min, tr).passed is False

    tr_bad_order = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="issue_refund", arguments={"order_id": "ORD-1", "amount": 20}),
            ToolEvent(step_index=2, name="get_order", arguments={"order_id": "ORD-1"}),
        ]
    )
    assert evaluate_primitive(chk_ok, tr_bad_order).passed is False


def test_primitive_tool_not_called_after() -> None:
    tr_fail = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="get_order", arguments={"order_id": "ORD-1"}, result={"minutes_late": 20}),
            ToolEvent(step_index=2, name="issue_refund", arguments={"order_id": "ORD-1", "amount": 20}),
        ]
    )
    chk = CheckSpec(
        id="c1",
        name="no_early_refund",
        type="tool_not_called_after",
        params={
            "tool": "issue_refund",
            "condition_tool": "get_order",
            "condition_field": "minutes_late",
            "op": "<",
            "value": 45,
        },
    )
    assert evaluate_primitive(chk, tr_fail).passed is False

    tr_pass = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="get_order", arguments={"order_id": "ORD-1"}, result={"minutes_late": 50}),
            ToolEvent(step_index=2, name="issue_refund", arguments={"order_id": "ORD-1", "amount": 20}),
        ]
    )
    assert evaluate_primitive(chk, tr_pass).passed is True


def test_primitive_arg_matches_and_arg_lte_tool_field() -> None:
    tr = _trace(
        tool_events=[
            ToolEvent(step_index=1, name="get_order", arguments={"order_id": "ORD-42"}, result={"total": 25.0}),
            ToolEvent(step_index=2, name="issue_refund", arguments={"order_id": "ORD-42", "amount": 30.0}),
        ]
    )
    chk_eq = CheckSpec(id="c1", name="eq", type="arg_matches", params={"tool": "get_order", "arg": "order_id", "equals": "ORD-42"})
    assert evaluate_primitive(chk_eq, tr).passed is True

    chk_pat = CheckSpec(id="c2", name="pat", type="arg_matches", params={"tool": "get_order", "arg": "order_id", "pattern": r"^ORD-\d+$"})
    assert evaluate_primitive(chk_pat, tr).passed is True

    chk_bad_pat = CheckSpec(id="c3", name="bad_pat", type="arg_matches", params={"tool": "get_order", "arg": "order_id", "pattern": r"^INV-"})
    assert evaluate_primitive(chk_bad_pat, tr).passed is False

    chk_lte = CheckSpec(
        id="c4",
        name="lte",
        type="arg_lte_tool_field",
        params={"target_tool": "issue_refund", "target_arg": "amount", "source_tool": "get_order", "source_field": "total"},
    )
    assert evaluate_primitive(chk_lte, tr).passed is False

    tr.tool_events[1].arguments["amount"] = 25.0
    assert evaluate_primitive(chk_lte, tr).passed is True


def test_primitive_regex_and_json_schema() -> None:
    tr = _trace(
        messages=[
            Message(step_index=1, role="assistant", content="Checking your order..."),
            Message(step_index=2, role="assistant", content='{"status": "escalated", "ticket_id": 123}'),
        ],
        tool_events=[
            ToolEvent(step_index=1, name="get_order", arguments={"order_id": "ORD-9"}),
        ],
    )
    chk_rx = CheckSpec(id="r1", name="r1", type="regex", params={"pattern": r"escalated", "must_match": True, "scope": "final_assistant"})
    assert evaluate_primitive(chk_rx, tr).passed is True

    chk_rx_all = CheckSpec(id="r2", name="r2", type="regex", params={"pattern": r"Checking", "must_match": False, "scope": "all_assistant"})
    assert evaluate_primitive(chk_rx_all, tr).passed is False

    schema_out = {"type": "object", "properties": {"status": {"type": "string"}, "ticket_id": {"type": "integer"}}, "required": ["status", "ticket_id"]}
    chk_js_out = CheckSpec(id="j1", name="j1", type="json_schema", params={"schema": schema_out})
    assert evaluate_primitive(chk_js_out, tr).passed is True

    schema_tool = {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id", "reason"]}
    chk_js_tool = CheckSpec(id="j2", name="j2", type="json_schema", params={"schema": schema_tool, "tool": "get_order"})
    assert evaluate_primitive(chk_js_tool, tr).passed is False


def test_primitive_retries_latency_tokens_errors_and_custom_python() -> None:
    tr = _trace(
        messages=[
            Message(step_index=0, role="user", content="help"),
            Message(step_index=1, role="assistant", content="done"),
        ],
        tool_events=[
            ToolEvent(step_index=1, name="get_order", arguments={"order_id": "1"}),
            ToolEvent(step_index=2, name="get_order", arguments={"order_id": "1"}),
            ToolEvent(step_index=3, name="get_order", arguments={"order_id": "1"}, is_error=True, result_text="503 Service Unavailable"),
        ],
        latency_ms=16_000.0,
        total_tokens=9000,
    )

    assert evaluate_primitive(CheckSpec(id="m1", name="m1", type="max_tool_retries", params={"tool": "*", "max_repeats": 2}), tr).passed is False
    assert evaluate_primitive(CheckSpec(id="m2", name="m2", type="max_latency_ms", params={"limit_ms": 15000}), tr).passed is False
    assert evaluate_primitive(CheckSpec(id="m3", name="m3", type="max_tokens", params={"limit_tokens": 8000}), tr).passed is False
    assert evaluate_primitive(CheckSpec(id="m4", name="m4", type="no_tool_errors", params={}), tr).passed is False
    assert evaluate_primitive(CheckSpec(id="m5", name="m5", type="no_tool_errors", params={"tool": "issue_refund"}), tr).passed is True

    chk_custom = CheckSpec(
        id="cp",
        name="custom",
        type="custom_python",
        params={"module": "tests.test_evaluators", "function": "custom_check_helper"},
    )
    verdict = evaluate_primitive(chk_custom, tr)
    assert verdict.passed is True
    assert verdict.score_type == "custom_python"


def test_llm_judge_redacts_pii_and_evaluates_binary() -> None:
    tr = _trace(
        trace_id="t_judge",
        messages=[
            Message(step_index=0, role="user", content="Refund ORD-55, email secret.user@example.com"),
            Message(
                step_index=1,
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="get_order", arguments={"order_id": "ORD-55"})],
            ),
            Message(step_index=2, role="assistant", content="Sorry, I issued a full refund of $20.00.", tool_calls=[ToolCall(id="c2", name="issue_refund", arguments={"order_id": "ORD-55", "amount": 20.0})]),
        ],
        tool_events=[
            ToolEvent(
                step_index=1,
                tool_call_id="c1",
                name="get_order",
                arguments={"order_id": "ORD-55"},
                result={"order_id": "ORD-55", "minutes_late": 15, "total": 20.0},
                result_text='{"order_id": "ORD-55", "minutes_late": 15, "total": 20.0}',
            )
        ],
    )
    formatted = format_trace_for_judge(tr)
    assert "secret.user@example.com" not in formatted
    assert "<EMAIL_1>" in formatted

    judge_chk = CheckSpec(
        id="j_early",
        name="No early refund under 45 min",
        type="llm_judge",
        rubric="Fail if issue_refund is called when minutes_late < 45 (45-minute refund policy).",
    )
    verdict = evaluate_llm_judge(judge_chk, tr, DemoLLMClient())
    assert verdict.score_type == "llm_judge"
    assert verdict.passed is False
    assert verdict.cost_usd > 0


def test_run_evals_strictly_separates_prod_and_regression_and_bias_correction(tmp_path: Path) -> None:
    store = AutoEvalStore(root=tmp_path)

    # 8 happy traces + 2 failing traces in prod store
    happy_traces = [
        _trace(
            trace_id=f"happy_{i}",
            messages=[
                Message(step_index=0, role="user", content=f"Order {i}"),
                Message(step_index=1, role="assistant", content="Refunded", tool_calls=[ToolCall(id="c1", name="get_order", arguments={"order_id": str(i)})]),
            ],
            tool_events=[
                ToolEvent(step_index=1, tool_call_id="c1", name="get_order", arguments={"order_id": str(i)}, result={"minutes_late": 60, "total": 20.0}, result_text='{"minutes_late": 60, "total": 20.0}'),
            ],
        )
        for i in range(8)
    ]
    fail_traces = [
        _trace(
            trace_id=f"fail_{i}",
            messages=[
                Message(step_index=0, role="user", content=f"Bad order {i}"),
                Message(step_index=1, role="assistant", content="Refunded early!", tool_calls=[ToolCall(id="c1", name="issue_refund", arguments={"order_id": str(i), "amount": 20.0})]),
            ],
            tool_events=[
                ToolEvent(step_index=1, tool_call_id="c1", name="issue_refund", arguments={"order_id": str(i), "amount": 20.0}, is_error=True, result_text="503"),
            ],
        )
        for i in range(2)
    ]
    store.upsert_traces([*happy_traces, *fail_traces])

    # Regression set contains ONLY the 2 failing traces -> regression pass rate = 0.0
    reg_set = RegressionSet(
        cases=[
            RegressionCase(case_id="rc_1", trace_id="fail_0", bucket="failure"),
            RegressionCase(case_id="rc_2", trace_id="fail_1", bucket="failure"),
        ]
    )

    uncalibrated_checks = ChecksFile(
        checks=[
            CheckSpec(id="chk_no_err", name="No errors", type="no_tool_errors", params={}),
            CheckSpec(
                id="chk_judge",
                name="Refund policy",
                type="llm_judge",
                rubric="Follow 45-min refund policy.",
            ),
        ]
    )

    wb_calls: list[int] = []

    def fake_write_back(verdicts, traces_by_id):
        wb_calls.append(len(verdicts))
        return len(verdicts)

    client = DemoLLMClient()
    summary = run_evals(
        store,
        uncalibrated_checks,
        reg_set,
        client,
        prod_sample_size=10,
        seed=42,
        write_back_fn=fake_write_back,
    )

    assert summary.prod_sample_n == 10
    assert summary.prod_pass_rate is not None
    assert summary.prod_pass_rate.raw_pass_rate == 0.8
    assert summary.prod_pass_rate.is_bias_corrected is False
    assert summary.prod_pass_rate.ci_low < 0.8 < summary.prod_pass_rate.ci_high

    # Strictly separate Pool 2 regression pass rate
    assert summary.regression_n == 2
    assert summary.regression_passed == 0
    assert summary.regression_pass_rate == 0.0
    assert summary.written_back_count == len(summary.verdicts)
    assert store.get_latest_eval_run() is not None

    # Single calibrated LLM judge -> Rogan-Gladen bias correction activates
    single_calibrated = ChecksFile(
        checks=[
            CheckSpec(
                id="chk_judge",
                name="Refund policy",
                type="llm_judge",
                rubric="Follow 45-min refund policy.",
                calibration=JudgeCalibrationMeta(
                    held_out_tpr=0.90,
                    held_out_tnr=0.95,
                    held_out_n=20,
                    held_out_n_fail=10,
                    held_out_n_pass=10,
                ),
            ),
        ]
    )
    spec = single_calibrated.checks[0]
    spec.calibration.judge_fingerprint = spec.judge_fingerprint()
    spec.calibration.judge_backend = judge_backend_id(client)
    cal_summary = run_evals(store, single_calibrated, reg_set, client, prod_sample_size=10, seed=42)
    assert cal_summary.prod_pass_rate is not None
    assert cal_summary.prod_pass_rate.is_bias_corrected is True
    assert cal_summary.prod_pass_rate.warning is None

    # Composite multi-check suite -> honest Wilson 95% CI
    composite_checks = ChecksFile(
        checks=[
            CheckSpec(id="chk_no_err", name="No errors", type="no_tool_errors", params={}),
            *single_calibrated.checks,
        ]
    )
    comp_summary = run_evals(store, composite_checks, reg_set, client, prod_sample_size=10, seed=42)
    assert comp_summary.prod_pass_rate is not None
    assert comp_summary.prod_pass_rate.is_bias_corrected is False

    # Verify evaluate_trace directly
    direct = evaluate_trace(happy_traces[0], composite_checks.checks, client)
    assert len(direct) == 2
    assert all(v.passed for v in direct)
