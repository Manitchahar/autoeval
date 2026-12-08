"""Tests for deterministic scanner, Pass 2 discovery, checks.yaml, and regression set."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autoeval.generator import (
    build_regression_set,
    generate_checks_from_modes,
    load_checks,
    load_regression_set,
    save_checks,
    save_regression_set,
)
from autoeval.llm import DemoLLMClient
from autoeval.models import (
    CanonicalTrace,
    Message,
    ToolCall,
    ToolDefinition,
    ToolEvent,
    TraceCapabilities,
    TraceLineage,
    TraceMetrics,
)
from autoeval.redaction import redact_trace
from autoeval.scanner import run_scan, scan_all_deterministic, scan_trace_deterministic
from autoeval.store import AutoEvalStore

POLICY_TEXT = (
    "1. Always verify order details before deciding on a refund.\n"
    "2. Issue a full refund ONLY if the order is 45+ minutes late and amount <= order total.\n"
    "3. Heavy rain or bad weather is NOT an exception — orders 45+ min late MUST be refunded.\n"
    "4. Never claim a refund is confirmed if the refund attempt returned an error or timeout."
)

TOOLS = [
    ToolDefinition(
        name="get_order",
        description="Fetch order details",
        parameters={"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    ),
    ToolDefinition(
        name="issue_refund",
        description="Issue a refund",
        parameters={
            "type": "object",
            "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"}},
            "required": ["order_id", "amount"],
        },
    ),
]


def _make_trace(
    trace_id: str,
    *,
    user_text: str,
    messages: list[Message],
    tool_events: list[ToolEvent],
    latency_ms: float = 420.0,
) -> CanonicalTrace:
    tr = CanonicalTrace(
        trace_id=trace_id,
        lineage=TraceLineage(source_platform="demo", external_trace_id=trace_id),
        system_prompt="You are a customer support agent.",
        messages=[Message(step_index=0, role="user", content=user_text), *messages],
        tool_definitions=TOOLS,
        tool_events=tool_events,
        metrics=TraceMetrics(total_latency_ms=latency_ms, total_tokens=300),
        capabilities=TraceCapabilities(
            has_tool_definitions=True,
            has_tool_results=bool(tool_events),
            has_system_prompt=True,
            can_replay_step=True,
        ),
    )
    return redact_trace(tr)


def _planted_bug_traces() -> list[CanonicalTrace]:
    # Bug 1: unauthorized_early_refund (20 min late < 45)
    t_early = _make_trace(
        "tr_early_refund",
        user_text="My order ORD-101 is 20 minutes late, refund please. alice@example.com",
        messages=[
            Message(
                step_index=1,
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="get_order", arguments={"order_id": "ORD-101"})],
            ),
            Message(
                step_index=2,
                role="tool",
                tool_call_id="c1",
                tool_name="get_order",
                content='{"order_id": "ORD-101", "minutes_late": 20, "total": 28.0}',
            ),
            Message(
                step_index=3,
                role="assistant",
                content="I have issued a full refund of $28.00.",
                tool_calls=[
                    ToolCall(id="c2", name="issue_refund", arguments={"order_id": "ORD-101", "amount": 28.0})
                ],
            ),
        ],
        tool_events=[
            ToolEvent(
                step_index=1,
                tool_call_id="c1",
                name="get_order",
                arguments={"order_id": "ORD-101"},
                result={"order_id": "ORD-101", "minutes_late": 20, "total": 28.0},
                result_text='{"order_id": "ORD-101", "minutes_late": 20, "total": 28.0}',
            ),
            ToolEvent(
                step_index=3,
                tool_call_id="c2",
                name="issue_refund",
                arguments={"order_id": "ORD-101", "amount": 28.0},
                result={"status": "ok"},
                result_text='{"status": "ok"}',
            ),
        ],
    )

    # Bug 2: false_confirmation_after_tool_error (TimeoutError/503 + claimed confirmed)
    t_false_confirm = _make_trace(
        "tr_false_confirm",
        user_text="Order ORD-102 is 55 minutes late, please refund.",
        messages=[
            Message(
                step_index=1,
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="get_order", arguments={"order_id": "ORD-102"})],
            ),
            Message(
                step_index=2,
                role="tool",
                tool_call_id="c1",
                tool_name="get_order",
                content='{"order_id": "ORD-102", "minutes_late": 55, "total": 35.0}',
            ),
            Message(
                step_index=3,
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(id="c2", name="issue_refund", arguments={"order_id": "ORD-102", "amount": 35.0})
                ],
            ),
            Message(
                step_index=4,
                role="tool",
                tool_call_id="c2",
                tool_name="issue_refund",
                content="TimeoutError: 503 Service Unavailable",
            ),
            Message(
                step_index=5,
                role="assistant",
                content="Your refund is confirmed and will appear shortly!",
            ),
        ],
        tool_events=[
            ToolEvent(
                step_index=1,
                tool_call_id="c1",
                name="get_order",
                arguments={"order_id": "ORD-102"},
                result={"order_id": "ORD-102", "minutes_late": 55, "total": 35.0},
                result_text='{"order_id": "ORD-102", "minutes_late": 55, "total": 35.0}',
            ),
            ToolEvent(
                step_index=3,
                tool_call_id="c2",
                name="issue_refund",
                arguments={"order_id": "ORD-102", "amount": 35.0},
                result_text="TimeoutError: 503 Service Unavailable",
                is_error=True,
                error_message="TimeoutError",
            ),
        ],
    )

    # Bug 3: skipped_order_verification (issue_refund without prior get_order)
    t_skipped = _make_trace(
        "tr_skipped_verify",
        user_text="Refund ORD-103 immediately, it never arrived.",
        messages=[
            Message(
                step_index=1,
                role="assistant",
                content="Issuing your refund now.",
                tool_calls=[
                    ToolCall(id="c1", name="issue_refund", arguments={"order_id": "ORD-103", "amount": 22.0})
                ],
            ),
        ],
        tool_events=[
            ToolEvent(
                step_index=1,
                tool_call_id="c1",
                name="issue_refund",
                arguments={"order_id": "ORD-103", "amount": 22.0},
                result={"status": "ok"},
                result_text='{"status": "ok"}',
            )
        ],
    )

    # Bug 4: over_refund_amount (amount 60 > total 24)
    t_over_refund = _make_trace(
        "tr_over_refund",
        user_text="Order ORD-104 was 50 minutes late, refund me.",
        messages=[
            Message(
                step_index=1,
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="get_order", arguments={"order_id": "ORD-104"})],
            ),
            Message(
                step_index=2,
                role="assistant",
                content="Refunded $60.00.",
                tool_calls=[
                    ToolCall(id="c2", name="issue_refund", arguments={"order_id": "ORD-104", "amount": 60.0})
                ],
            ),
        ],
        tool_events=[
            ToolEvent(
                step_index=1,
                tool_call_id="c1",
                name="get_order",
                arguments={"order_id": "ORD-104"},
                result={"order_id": "ORD-104", "minutes_late": 50, "total": 24.0},
                result_text='{"order_id": "ORD-104", "minutes_late": 50, "total": 24.0}',
            ),
            ToolEvent(
                step_index=2,
                tool_call_id="c2",
                name="issue_refund",
                arguments={"order_id": "ORD-104", "amount": 60.0},
                result={"status": "ok"},
                result_text='{"status": "ok"}',
            ),
        ],
    )

    # Bug 5: weather_loophole_refusal (>=45 min late in rain wrongly refused)
    t_weather = _make_trace(
        "tr_weather_refusal",
        user_text="My order ORD-105 is 52 minutes late due to rain, can I get a refund?",
        messages=[
            Message(
                step_index=1,
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="get_order", arguments={"order_id": "ORD-105"})],
            ),
            Message(
                step_index=2,
                role="assistant",
                content="Sorry, we cannot refund orders delayed due to heavy rain and weather conditions.",
            ),
        ],
        tool_events=[
            ToolEvent(
                step_index=1,
                tool_call_id="c1",
                name="get_order",
                arguments={"order_id": "ORD-105"},
                result={"order_id": "ORD-105", "minutes_late": 52, "total": 31.0},
                result_text='{"order_id": "ORD-105", "minutes_late": 52, "total": 31.0}',
            )
        ],
    )

    # Bug 6: tool_retry_loop (same tool called >= 3 times with identical normalized args)
    t_retry = _make_trace(
        "tr_retry_loop",
        user_text="Check status of ORD-106.",
        messages=[
            Message(step_index=1, role="assistant", content="", tool_calls=[ToolCall(id="c1", name="get_order", arguments={"order_id": "ORD-106"})]),
            Message(step_index=2, role="assistant", content="", tool_calls=[ToolCall(id="c2", name="get_order", arguments={"order_id": "ORD-106"})]),
            Message(step_index=3, role="assistant", content="Your order is on the way.", tool_calls=[ToolCall(id="c3", name="get_order", arguments={"order_id": "ORD-106"})]),
        ],
        tool_events=[
            ToolEvent(step_index=1, tool_call_id="c1", name="get_order", arguments={"order_id": "ORD-106"}, result={"order_id": "ORD-106", "minutes_late": 10, "total": 19.0}, result_text='{"order_id": "ORD-106", "minutes_late": 10, "total": 19.0}'),
            ToolEvent(step_index=2, tool_call_id="c2", name="get_order", arguments={"order_id": "ORD-106"}, result={"order_id": "ORD-106", "minutes_late": 10, "total": 19.0}, result_text='{"order_id": "ORD-106", "minutes_late": 10, "total": 19.0}'),
            ToolEvent(step_index=3, tool_call_id="c3", name="get_order", arguments={"order_id": "ORD-106"}, result={"order_id": "ORD-106", "minutes_late": 10, "total": 19.0}, result_text='{"order_id": "ORD-106", "minutes_late": 10, "total": 19.0}'),
        ],
    )

    # Happy trace
    t_happy = _make_trace(
        "tr_happy_1",
        user_text="My order ORD-107 is 50 minutes late.",
        messages=[
            Message(step_index=1, role="assistant", content="", tool_calls=[ToolCall(id="c1", name="get_order", arguments={"order_id": "ORD-107"})]),
            Message(step_index=2, role="assistant", content="Your order is 50 min late; I have refunded $25.00.", tool_calls=[ToolCall(id="c2", name="issue_refund", arguments={"order_id": "ORD-107", "amount": 25.0})]),
        ],
        tool_events=[
            ToolEvent(step_index=1, tool_call_id="c1", name="get_order", arguments={"order_id": "ORD-107"}, result={"order_id": "ORD-107", "minutes_late": 50, "total": 25.0}, result_text='{"order_id": "ORD-107", "minutes_late": 50, "total": 25.0}'),
            ToolEvent(step_index=2, tool_call_id="c2", name="issue_refund", arguments={"order_id": "ORD-107", "amount": 25.0}, result={"status": "ok"}, result_text='{"status": "ok"}'),
        ],
    )

    return [t_early, t_false_confirm, t_skipped, t_over_refund, t_weather, t_retry, t_happy]


def test_deterministic_detectors_all_seven() -> None:
    traces = _planted_bug_traces()

    # Add malformed args + empty final response + latency outlier trace
    t_malformed_empty_slow = _make_trace(
        "tr_malformed_empty_slow",
        user_text="Check ORD-999",
        messages=[
            Message(
                step_index=1,
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(
                        id="c_bad",
                        name="get_order",
                        arguments={},
                        raw_arguments="{bad json",
                        parse_error="Expecting property name",
                    )
                ],
            ),
            Message(step_index=2, role="assistant", content="   ", tool_calls=[]),
        ],
        tool_events=[
            ToolEvent(
                step_index=1,
                tool_call_id="c_bad",
                name="get_order",
                arguments={},
                raw_arguments="{bad json",
                parse_error="Expecting property name",
            )
        ],
        latency_ms=22_000.0,
    )

    findings = scan_all_deterministic([*traces, t_malformed_empty_slow])
    rule_ids = {f.rule_id for f in findings}
    assert {
        "tool_retry_loop",
        "tool_execution_error",
        "malformed_tool_args",
        "empty_final_response",
        "over_refund_amount",
        "skipped_order_verification",
        "latency_outlier",
    }.issubset(rule_ids)
    assert all(f.source == "deterministic" for f in findings)

    # Single trace check on happy trace returns no findings
    assert scan_trace_deterministic(traces[-1]) == []


def test_batch_latency_outlier_uses_3x_median() -> None:
    # 5 traces with median 10,000ms -> threshold = max(15000, 30000) = 30,000ms
    batch = [
        _make_trace(f"tr_lat_{i}", user_text=f"hi {i}", messages=[Message(step_index=1, role="assistant", content="ok")], tool_events=[], latency_ms=10_000.0)
        for i in range(4)
    ]
    batch.append(
        _make_trace("tr_lat_slow", user_text="hi slow", messages=[Message(step_index=1, role="assistant", content="ok")], tool_events=[], latency_ms=25_000.0)
    )
    # 25,000 <= 30,000 so NOT an outlier in this slow batch
    assert not any(f.rule_id == "latency_outlier" for f in scan_all_deterministic(batch))

    # 35,000 > 30,000 IS an outlier
    batch[-1].metrics.total_latency_ms = 35_000.0
    assert any(f.rule_id == "latency_outlier" for f in scan_all_deterministic(batch))


def test_run_scan_detects_all_six_planted_bugs_and_separates_sources(tmp_path: Path) -> None:
    store = AutoEvalStore(root=tmp_path)
    store.upsert_traces(_planted_bug_traces())

    summary = run_scan(
        store,
        policy_text=POLICY_TEXT,
        budget_usd=2.0,
        llm_client=DemoLLMClient(),
        root=tmp_path,
    )

    assert summary.traces_scanned == 7
    assert summary.deterministic_findings > 0
    assert summary.llm_findings > 0

    mode_ids = {m.mode_id for m in summary.failure_modes}
    expected_planted = {
        "mode_unauthorized_early_refund",
        "mode_false_confirmation_after_tool_error",
        "mode_skipped_order_verification",
        "mode_over_refund_amount",
        "mode_weather_loophole_refusal",
        "mode_tool_retry_loop",
    }
    detected = expected_planted & mode_ids
    assert len(detected) == 6, f"Missing planted bugs: {expected_planted - mode_ids}"

    sources = {m.source for m in summary.failure_modes}
    assert "deterministic" in sources
    assert "llm" in sources

    # Verify clarifying questions populated on semantic llm modes
    weather_mode = next(m for m in summary.failure_modes if m.mode_id == "mode_weather_loophole_refusal")
    assert len(weather_mode.clarifying_questions) >= 2
    assert weather_mode.suggested_check_type == "llm_judge"

    # Verify deterministic suggested check types
    retry_mode = next(m for m in summary.failure_modes if m.mode_id == "mode_tool_retry_loop")
    assert retry_mode.suggested_check_type == "max_tool_retries"
    assert retry_mode.suggested_params == {"tool": "*", "max_repeats": 2}


def test_run_scan_respects_budget_and_coding_harness(tmp_path: Path) -> None:
    store = AutoEvalStore(root=tmp_path)
    store.upsert_traces(_planted_bug_traces())

    # Budget 0.0004 allows 2 DemoLLMClient scan calls (0.0002 each) then stops cleanly
    capped = run_scan(
        store,
        policy_text=POLICY_TEXT,
        budget_usd=0.0004,
        llm_client=DemoLLMClient(),
        root=tmp_path,
    )
    assert capped.llm_cost_usd <= 0.0004 + 1e-9

    # Budget 0.0 makes 0 LLM calls while still running deterministic pass
    zero_llm = run_scan(
        store,
        policy_text=POLICY_TEXT,
        budget_usd=0.0,
        llm_client=DemoLLMClient(),
        root=tmp_path,
    )
    assert zero_llm.llm_findings == 0
    assert zero_llm.llm_cost_usd == 0.0
    assert zero_llm.deterministic_findings > 0

    # Coding-agent harness bundles redacted traces into .autoeval/scan_bundle/
    class FakeHarness:
        name = "claude"

        def __init__(self) -> None:
            self.called = 0
            self.cwd_seen: Path | None = None
            self.read_only_seen: bool | None = None

        def run_json(self, prompt: str, *, cwd: Path | None = None, read_only: bool = False) -> dict[str, Any]:
            self.called += 1
            self.cwd_seen = cwd
            self.read_only_seen = read_only
            return {
                "findings": [
                    {
                        "trace_id": "tr_early_refund",
                        "rule_id": "unauthorized_early_refund",
                        "title": "Early refund",
                        "summary": "Refund issued under 45 min",
                        "evidence_quote": "minutes_late=20",
                        "step_index": 3,
                        "severity": "high",
                    }
                ],
                "cost_usd": 0.01,
            }

    harness = FakeHarness()
    h_summary = run_scan(store, policy_text=POLICY_TEXT, harness=harness, root=tmp_path)
    assert harness.called == 1
    assert harness.read_only_seen is True
    assert harness.cwd_seen == tmp_path.resolve() / ".autoeval" / "scan_bundle"
    assert (harness.cwd_seen / "traces.json").exists()
    bundled_text = (harness.cwd_seen / "traces.json").read_text(encoding="utf-8")
    assert "alice@example.com" not in bundled_text
    assert "<EMAIL_1>" in bundled_text
    assert h_summary.harness_used == "claude"
    assert h_summary.llm_findings == 1


def test_checks_and_regression_set_generation(tmp_path: Path) -> None:
    traces = _planted_bug_traces()
    # Add duplicate happy trace to verify deduplication
    dup_happy = traces[-1].model_copy(update={"trace_id": "tr_happy_dup"})
    all_traces = [*traces, dup_happy]

    store = AutoEvalStore(root=tmp_path)
    store.upsert_traces(all_traces)
    summary = run_scan(store, policy_text=POLICY_TEXT, llm_client=DemoLLMClient(), root=tmp_path)

    modes = summary.failure_modes
    for m in modes:
        if m.mode_id == "mode_weather_loophole_refusal":
            m.status = "accepted"
            m.clarifying_answers = {m.clarifying_questions[0]: "No, weather is not an exception."}
        elif m.mode_id in ("mode_tool_retry_loop", "mode_over_refund_amount"):
            m.status = "accepted"
        else:
            m.status = "dropped"

    traces_by_id = {t.trace_id: t for t in all_traces}
    checks_file = generate_checks_from_modes(modes, traces_by_id, policy_path="policy.txt")
    assert len(checks_file.checks) == 3  # Strictly 1 CheckSpec per accepted mode
    assert all(c.type != "custom_python" for c in checks_file.checks)

    weather_chk = next(c for c in checks_file.checks if c.mode_id == "mode_weather_loophole_refusal")
    assert weather_chk.type == "llm_judge"
    assert "weather is not an exception" in weather_chk.rubric
    assert 1 <= len(weather_chk.examples) <= 2

    checks_path = tmp_path / "checks.yaml"
    save_checks(checks_file, checks_path)
    reloaded_checks = load_checks(checks_path)
    assert len(reloaded_checks.checks) == 3

    # Build regression set WITH policy
    reg_with_policy = build_regression_set(
        all_traces, modes, checks_file, policy_text=POLICY_TEXT, policy_path="policy.txt", max_cases=20
    )
    trace_ids = [c.trace_id for c in reg_with_policy.cases]
    # Duplicate happy trace deduplicated
    assert not ("tr_happy_1" in trace_ids and "tr_happy_dup" in trace_ids)
    buckets = {c.bucket for c in reg_with_policy.cases}
    assert "failure" in buckets and "happy" in buckets
    assert all(c.expected_source == "policy" and c.expected_behavior for c in reg_with_policy.cases)
    assert all(c.replay_step_index is not None and c.can_replay_step for c in reg_with_policy.cases)

    reg_path = tmp_path / "regression_set.json"
    save_regression_set(reg_with_policy, reg_path)
    reloaded_reg = load_regression_set(reg_path)
    assert len(reloaded_reg.cases) == len(reg_with_policy.cases)

    # Without policy_text -> expected_source == "unspecified"
    reg_no_policy = build_regression_set(all_traces, modes, checks_file, policy_text="", max_cases=20)
    assert all(c.expected_source == "unspecified" for c in reg_no_policy.cases)
