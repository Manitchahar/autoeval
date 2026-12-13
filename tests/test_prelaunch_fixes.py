"""Regression tests for the remaining formal-audit findings fixed before launch."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from autoeval.evaluators.primitives import evaluate_primitive as evaluate_check
from autoeval.evaluators.runner import run_evals
from autoeval.llm import DemoLLMClient
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    FailureMode,
    Message,
    RegressionCase,
    RegressionSet,
    ScanSummary,
    ToolEvent,
    TraceLineage,
)
from autoeval.redaction import redact_trace
from autoeval.replay.step_replay import _candidate_trace, _with_system_prompt
from autoeval.scanner.discovery import format_redacted_trace_summary
from autoeval.store import AutoEvalStore

EPOCH = datetime(2025, 1, 1, tzinfo=UTC)


def _trace(trace_id: str = "t-0", **fields) -> CanonicalTrace:
    fields.setdefault("lineage", TraceLineage(external_trace_id=trace_id))
    return CanonicalTrace(trace_id=trace_id, **fields)


# ---- RED-3: Pass 2 scanner must not send a raw system prompt ----------------


def test_scanner_summary_redacts_system_prompt():
    trace = _trace(
        system_prompt="Escalate to ops@secret-corp.com if refunds fail.",
        messages=[Message(role="user", content="hi"), Message(role="assistant", content="hello")],
    )
    for candidate in (trace, redact_trace(trace)):
        summary = format_redacted_trace_summary(candidate)
        assert "ops@secret-corp.com" not in summary
        assert "<EMAIL_1>" in summary


# ---- ST-1 / ST-4: store upserts and chronological ordering ------------------


def test_upsert_refreshes_created_at_and_orders_mixed_offsets(tmp_path: Path):
    store = AutoEvalStore(root=tmp_path)
    ist = timezone(timedelta(hours=5, minutes=30))
    early = _trace("early", created_at=datetime(2026, 1, 1, 15, 0, tzinfo=ist))  # 09:30 UTC
    late = _trace("late", created_at=datetime(2026, 1, 1, 12, 0, tzinfo=UTC))
    store.upsert_traces([early, late])
    assert [t.trace_id for t in store.list_traces()] == ["late", "early"]

    moved = early.model_copy(update={"created_at": datetime(2026, 1, 2, tzinfo=UTC)})
    store.upsert_traces([moved])
    assert [t.trace_id for t in store.list_traces()] == ["early", "late"]


def test_failure_modes_from_older_scans_are_not_clobbered(tmp_path: Path):
    store = AutoEvalStore(root=tmp_path)
    mode = FailureMode(mode_id="m1", name="Timeout lie", description="d", source="llm")
    for i, scan_id in enumerate(("scan-a", "scan-b")):
        store.save_scan(
            ScanSummary(
                scan_id=scan_id,
                created_at=EPOCH + timedelta(hours=i),
                traces_scanned=1,
                deterministic_findings=0,
                llm_findings=0,
                failure_modes=[mode],
            )
        )
    assert len(store.list_failure_modes("scan-a")) == 1
    assert len(store.list_failure_modes("scan-b")) == 1


def test_legacy_failure_modes_table_is_migrated(tmp_path: Path):
    db = tmp_path / ".autoeval" / "autoeval.db"
    db.parent.mkdir(parents=True)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE failure_modes (mode_id TEXT PRIMARY KEY, scan_id TEXT NOT NULL,"
            " status TEXT NOT NULL, payload_json TEXT NOT NULL)"
        )
        conn.execute("INSERT INTO failure_modes VALUES ('m1', 'scan-a', 'new', '{}')")
    conn.close()
    store = AutoEvalStore(path=db)
    with sqlite3.connect(db) as conn:
        pk = [row[1] for row in conn.execute("PRAGMA table_info(failure_modes)") if row[5]]
        rows = conn.execute("SELECT mode_id, scan_id FROM failure_modes").fetchall()
    conn.close()
    assert sorted(pk) == ["mode_id", "scan_id"]
    assert rows == [("m1", "scan-a")]
    del store


# ---- PRM-3 / PRM-4: evaluator primitives -----------------------------------


def _refund_bound_check() -> CheckSpec:
    return CheckSpec(
        id="bound",
        name="Refund within order total",
        type="arg_lte_tool_field",
        params={
            "target_tool": "issue_refund",
            "target_arg": "amount",
            "source_tool": "get_order",
            "source_field": "total",
        },
    )


def test_arg_bound_enforced_when_target_called_before_source():
    trace = _trace(
        tool_events=[
            ToolEvent(step_index=0, name="issue_refund", arguments={"amount": 999}),
            ToolEvent(step_index=1, name="get_order", result={"total": 10}),
        ]
    )
    verdict = evaluate_check(_refund_bound_check(), trace)
    assert verdict.passed is False


def test_no_tool_errors_ignores_benign_numbers_in_structured_results():
    check = CheckSpec(id="nte", name="No tool errors", type="no_tool_errors", params={"tool": "*"})
    benign = _trace(
        tool_events=[
            ToolEvent(
                step_index=0,
                name="get_address",
                result={"address": "503 Main St", "error_count": 0},
                result_text='{"address": "503 Main St", "error_count": 0}',
            )
        ]
    )
    assert evaluate_check(check, benign).passed is True

    failing = _trace(
        tool_events=[
            ToolEvent(step_index=0, name="issue_refund", result_text="TimeoutError: 503 Service Unavailable")
        ]
    )
    assert evaluate_check(check, failing).passed is False


# ---- RUN-1: overlapping pools are judged and counted once ------------------


def test_eval_pools_do_not_double_count_overlap(tmp_path: Path):
    store = AutoEvalStore(root=tmp_path)
    traces = [
        _trace(f"t-{i}", messages=[Message(role="assistant", content="ok" if i else "bad")])
        for i in range(3)
    ]
    store.upsert_traces(traces)
    check = CheckSpec(
        id="ok", name="Says ok", type="regex",
        params={"pattern": "ok", "must_match": True, "scope": "final_assistant"},
    )
    reg = RegressionSet(
        cases=[RegressionCase(case_id="c0", trace_id="t-0", bucket="failure")]
    )
    summary = run_evals(store, ChecksFile(checks=[check]), reg, DemoLLMClient(), prod_sample_size=3)
    # 3 unique traces, 2 pass: overlap of t-0 must not drag the rate to 2/4.
    assert summary.per_check_pass_rates["ok"] == round(2 / 3, 4)


# ---- RE-4: replay redaction never reuses a history placeholder ---------------


def test_replay_prompt_pii_does_not_collide_with_history_placeholders():
    trace = redact_trace(
        _trace(
            messages=[
                Message(role="user", step_index=0, content="I am alice@example.com"),
                Message(role="assistant", step_index=1, content="Thanks"),
            ]
        )
    )
    prompt = "Escalate to bob@example.com"
    prefix = _with_system_prompt(list(trace.messages[:1]), prompt)  # as run_step_replay does
    assistant = Message(role="assistant", step_index=1, content="noted")
    candidate = _candidate_trace(trace, prefix, 1, assistant, prompt)
    system = next(m for m in candidate.redacted_messages if m.role == "system")
    user = next(m for m in candidate.redacted_messages if m.role == "user")
    assert "bob@example.com" not in system.content
    assert user.content == "I am <EMAIL_1>"
    assert "<EMAIL_1>" not in system.content


def test_replay_keeps_rebuilt_prior_tool_events_redacted():
    from autoeval.models import ToolCall

    trace = redact_trace(
        _trace(
            messages=[
                Message(role="user", step_index=0, content="refund"),
                Message(
                    role="assistant",
                    step_index=1,
                    content="",
                    tool_calls=[ToolCall(id="c1", name="get_order", arguments={"email": "a@b.co"})],
                ),
                Message(role="tool", step_index=2, tool_call_id="c1", content='{"total": 5}'),
                Message(role="assistant", step_index=3, content="done"),
            ]
        )
    )
    assert not trace.tool_events  # forces the extract_tool_events fallback
    assistant = Message(role="assistant", step_index=3, content="ok")
    candidate = _candidate_trace(trace, list(trace.messages[:3]), 3, assistant, None)
    assert candidate.redacted_tool_events, "prior tool events were dropped"
    assert "a@b.co" not in str([e.model_dump() for e in candidate.redacted_tool_events])
