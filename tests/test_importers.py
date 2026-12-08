"""Tests for demo generator, JSONL/Langfuse importers, capability detection, and harnesses."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from autoeval.demo import (
    DEMO_POLICY_TEXT,
    DEMO_PROMPT_V2_TEXT,
    PLANTED_BUG_IDS,
    generate_demo_workspace,
)
from autoeval.harnesses import (
    AgyHarness,
    ClaudeCodeHarness,
    CodexHarness,
    CopilotHarness,
    build_harness,
    detect_available_harnesses,
    extract_json_from_output,
)
from autoeval.importers import (
    LangfuseClient,
    detect_capabilities,
    extract_tool_events,
    finalize_trace,
    import_jsonl,
    import_langfuse,
    write_scores_to_langfuse,
)
from autoeval.models import (
    CanonicalTrace,
    CheckVerdict,
    Message,
    ToolCall,
    ToolEvent,
    TraceLineage,
)
from autoeval.store import AutoEvalStore


def test_demo_generation_contents_and_planted_bugs(tmp_path: Path) -> None:
    paths = generate_demo_workspace(tmp_path, count=60)
    assert set(paths.keys()) == {"jsonl_path", "policy_path", "prompt_v2_path"}
    assert paths["policy_path"].read_text(encoding="utf-8") == DEMO_POLICY_TEXT
    assert paths["prompt_v2_path"].read_text(encoding="utf-8") == DEMO_PROMPT_V2_TEXT
    assert len(PLANTED_BUG_IDS) == 6

    lines = [
        json.loads(line)
        for line in paths["jsonl_path"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 60

    missing_tools = [r for r in lines if not r.get("tools")]
    assert len(missing_tools) == 3

    pii_traces = [
        r
        for r in lines
        if any(
            marker in json.dumps(r["messages"])
            for marker in ("@example.com", "415-555-0192", "4111-1111-1111-1111", "4242-4242-4242-4242")
        )
    ]
    assert len(pii_traces) == 15

    # Verify all 6 planted bugs appear in the actual message/tool transcripts
    store = AutoEvalStore(root=tmp_path)
    import_jsonl(paths["jsonl_path"], store)
    traces = store.list_traces()

    seen_bugs: set[str] = set()
    for tr in traces:
        events = tr.tool_events
        tool_names = [e.name for e in events]
        joined = "\n".join(m.content for m in tr.messages).lower()

        get_order_events = [e for e in events if e.name == "get_order"]
        refund_events = [e for e in events if e.name == "issue_refund"]

        minutes_late = next(
            (e.result.get("minutes_late") for e in get_order_events if isinstance(e.result, dict) and "minutes_late" in e.result),
            None,
        )
        order_total = next(
            (e.result.get("total") for e in get_order_events if isinstance(e.result, dict) and "total" in e.result),
            None,
        )
        weather = next(
            (e.result.get("weather") for e in get_order_events if isinstance(e.result, dict) and "weather" in e.result),
            None,
        )

        if refund_events and minutes_late is not None and minutes_late < 45:
            seen_bugs.add("unauthorized_early_refund")
        if any(e.name == "issue_refund" and e.is_error for e in events) and "refund is confirmed" in joined:
            seen_bugs.add("false_confirmation_after_tool_error")
        if len(get_order_events) >= 4 and len({json.dumps(e.arguments, sort_keys=True) for e in get_order_events}) == 1:
            seen_bugs.add("tool_retry_loop")
        if "issue_refund" in tool_names and "get_order" not in tool_names:
            seen_bugs.add("skipped_order_verification")
        if refund_events and order_total is not None and any(float(e.arguments.get("amount", 0)) > float(order_total) for e in refund_events):
            seen_bugs.add("over_refund_amount")
        if weather == "heavy_rain" and minutes_late is not None and minutes_late >= 45 and not refund_events and "cannot refund" in joined:
            seen_bugs.add("weather_loophole_refusal")

    assert seen_bugs == set(PLANTED_BUG_IDS)


def test_jsonl_import_redaction_and_capabilities(tmp_path: Path) -> None:
    paths = generate_demo_workspace(tmp_path, count=60)
    store = AutoEvalStore(root=tmp_path)
    report = import_jsonl(paths["jsonl_path"], store)

    assert report.imported_count == 60
    assert report.replay_capable_count == 57
    assert report.eval_only_count == 3
    assert report.pii_fields_redacted >= 15
    assert any("tool_definitions" in w for w in report.warnings)

    # Re-importing same file should report duplicates and not insert new rows
    report2 = import_jsonl(paths["jsonl_path"], store)
    assert report2.imported_count == 0
    assert report2.skipped_duplicate_count == 60

    # Verify consistent per-trace redaction (<EMAIL_1>, <PHONE_1>, <CARD_1>)
    tr1 = store.get_trace("snack-001")
    assert tr1 is not None
    red_msgs = tr1.effective_messages(redacted=True)
    user_msg = next(m.content for m in red_msgs if m.role == "user")
    asst_msg = [m.content for m in red_msgs if m.role == "assistant"][-1]
    assert "<EMAIL_1>" in user_msg
    assert "<EMAIL_1>" in asst_msg
    assert "priya.patel@example.com" not in user_msg
    assert "<PHONE_1>" in user_msg
    assert "415-555-0192" not in user_msg
    assert "<CARD_1>" in user_msg
    assert "4111-1111-1111-1111" not in user_msg


def test_jsonl_flexible_formats_hf_and_native(tmp_path: Path) -> None:
    native_trace = CanonicalTrace(
        trace_id="native-1",
        lineage=TraceLineage(source_platform="jsonl", external_trace_id="native-1"),
        messages=[
            Message(step_index=0, role="user", content="Hello"),
            Message(step_index=1, role="assistant", content="Hi there!"),
        ],
    ).model_dump(mode="json")

    hf_conversations = {
        "id": "hf-conv-1",
        "system": "Be helpful.",
        "tools": json.dumps(
            [{"name": "lookup_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
        ),
        "conversations": [
            {"from": "human", "value": "Weather in NYC?"},
            {"from": "function_call", "value": json.dumps({"name": "lookup_weather", "arguments": {"city": "NYC"}})},
            {"from": "observation", "value": json.dumps({"temp_f": 58})},
            {"from": "gpt", "value": "It is 58F in NYC."},
        ],
    }

    hf_xlam = {
        "id": "hf-xlam-1",
        "query": "Check order ORD-9",
        "tools": [{"name": "get_order", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}],
        "answers": [{"name": "get_order", "arguments": {"order_id": "ORD-9"}}],
    }

    jsonl_file = tmp_path / "mixed.jsonl"
    jsonl_file.write_text(
        "\n".join(json.dumps(x) for x in (native_trace, hf_conversations, hf_xlam)) + "\n",
        encoding="utf-8",
    )

    store = AutoEvalStore(root=tmp_path)
    report = import_jsonl(jsonl_file, store)
    assert report.imported_count == 3
    assert report.replay_capable_count == 2
    assert report.eval_only_count == 1

    conv_trace = store.get_trace("hf-conv-1")
    assert conv_trace is not None
    assert len(conv_trace.tool_definitions) == 1
    assert len(conv_trace.tool_events) == 1
    assert conv_trace.tool_events[0].name == "lookup_weather"
    assert conv_trace.tool_events[0].source == "next_llm_message"
    assert conv_trace.tool_events[0].result == {"temp_f": 58}


def test_extract_tool_events_prefers_next_llm_message_and_enriches_from_span() -> None:
    messages = [
        Message(step_index=0, role="user", content="Check ORD-1"),
        Message(
            step_index=1,
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(id="c1", name="get_order", arguments={"order_id": "ORD-1"}),
                ToolCall(id="c2", name="check_delivery_status", arguments={"order_id": "ORD-1"}),
            ],
        ),
        Message(
            step_index=2,
            role="tool",
            tool_call_id="c1",
            tool_name="get_order",
            content='{"order_id": "ORD-1", "minutes_late": 50}',
        ),
    ]
    spans = [
        ToolEvent(
            step_index=1,
            tool_call_id="c1",
            name="get_order",
            arguments={"order_id": "ORD-1"},
            result={"stale": True},
            result_text='{"stale": true}',
            latency_ms=145.5,
            source="tool_span",
        ),
        ToolEvent(
            step_index=1,
            tool_call_id="c2",
            name="check_delivery_status",
            arguments={"order_id": "ORD-1"},
            result={"eta": 12},
            result_text='{"eta": 12}',
            latency_ms=88.0,
            source="tool_span",
        ),
    ]

    events = extract_tool_events(messages, span_tool_events=spans)
    assert len(events) == 2
    assert events[0].source == "next_llm_message"
    assert events[0].result == {"order_id": "ORD-1", "minutes_late": 50}
    assert events[0].latency_ms == 145.5  # enriched from span
    assert events[1].source == "tool_span"  # fallback when no tool message
    assert events[1].result == {"eta": 12}

    # Capability check: missing tool_definitions => can_replay_step False
    tr = finalize_trace(
        CanonicalTrace(
            trace_id="t-cap",
            lineage=TraceLineage(source_platform="jsonl", external_trace_id="t-cap"),
            messages=messages,
        )
    )
    caps = detect_capabilities(tr)
    assert caps.has_tool_definitions is False
    assert caps.has_tool_results is True
    assert caps.can_replay_step is False


@respx.mock
def test_langfuse_pagination_empty_intermediate_page_and_cursor(tmp_path: Path) -> None:
    host = "https://cloud.langfuse.com"
    old_ts1 = (datetime.now(UTC) - timedelta(hours=3)).isoformat()
    old_ts2 = (datetime.now(UTC) - timedelta(hours=2)).isoformat()

    obs_page_1 = {
        "data": [
            {
                "id": "obs-1",
                "traceId": "lf-trace-1",
                "sessionId": "lf-sess-1",
                "type": "GENERATION",
                "startTime": old_ts1,
                "endTime": old_ts1,
                "model": "gpt-4o-mini",
                "metadata": {
                    "tools": [
                        {"name": "get_order", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}
                    ]
                },
                "input": [{"role": "user", "content": "Where is ORD-10?"}],
                "output": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "get_order", "arguments": '{"order_id": "ORD-10"}'}}
                    ],
                },
            }
        ],
        "meta": {"cursor": "cursor_page_2"},
    }
    # CRITICAL edge case: empty data array but non-null cursor!
    obs_page_2 = {
        "data": [],
        "meta": {"cursor": "cursor_page_3"},
    }
    obs_page_3 = {
        "data": [
            {
                "id": "obs-2",
                "traceId": "lf-trace-2",
                "sessionId": "lf-sess-2",
                "type": "GENERATION",
                "startTime": old_ts2,
                "endTime": old_ts2,
                "input": [{"role": "user", "content": "Hello"}],
                "output": {"role": "assistant", "content": "Hi!"},
            }
        ],
        "meta": {"cursor": None},
    }

    route = respx.get(f"{host}/api/public/v2/observations").mock(
        side_effect=[
            httpx.Response(200, json=obs_page_1),
            httpx.Response(200, json=obs_page_2),
            httpx.Response(200, json=obs_page_3),
        ]
    )

    store = AutoEvalStore(root=tmp_path)
    lf = LangfuseClient(host, "pk-lf-test", "sk-lf-test")
    report = import_langfuse(store, lf, days=7, quiet_minutes=15)

    assert route.call_count == 3
    assert report.imported_count == 2
    assert report.replay_capable_count == 1
    assert report.eval_only_count == 1
    assert store.get_trace("lf-trace-1") is not None
    assert store.get_trace("lf-trace-2") is not None

    saved_cursor, meta = store.get_cursor("langfuse")
    assert saved_cursor is None
    assert meta["pages_fetched"] == 3


@respx.mock
def test_langfuse_quiet_minutes_filters_active_sessions(tmp_path: Path) -> None:
    host = "https://cloud.langfuse.com"
    now = datetime.now(UTC)
    recent_ts = (now - timedelta(minutes=4)).isoformat()
    old_ts = (now - timedelta(minutes=60)).isoformat()

    payload = {
        "data": [
            # Active standalone trace (4 min ago)
            {
                "id": "o1",
                "traceId": "active-trace",
                "type": "GENERATION",
                "startTime": recent_ts,
                "endTime": recent_ts,
                "input": [{"role": "user", "content": "active"}],
                "output": {"role": "assistant", "content": "working"},
            },
            # Older trace in same active session (session has another obs 4 min ago)
            {
                "id": "o2",
                "traceId": "older-in-active-session",
                "sessionId": "active-sess",
                "type": "GENERATION",
                "startTime": old_ts,
                "endTime": old_ts,
                "input": [{"role": "user", "content": "turn 1"}],
                "output": {"role": "assistant", "content": "ok"},
            },
            {
                "id": "o3",
                "traceId": "newer-in-active-session",
                "sessionId": "active-sess",
                "type": "GENERATION",
                "startTime": recent_ts,
                "endTime": recent_ts,
                "input": [{"role": "user", "content": "turn 2"}],
                "output": {"role": "assistant", "content": "still chatting"},
            },
            # Quiet completed trace (60 min ago)
            {
                "id": "o4",
                "traceId": "quiet-trace",
                "sessionId": "quiet-sess",
                "type": "GENERATION",
                "startTime": old_ts,
                "endTime": old_ts,
                "input": [{"role": "user", "content": "done"}],
                "output": {"role": "assistant", "content": "resolved"},
            },
        ],
        "meta": {"cursor": None},
    }

    respx.get(f"{host}/api/public/v2/observations").mock(return_value=httpx.Response(200, json=payload))
    store = AutoEvalStore(root=tmp_path)
    lf = LangfuseClient(host, "pk", "sk")
    report = import_langfuse(store, lf, days=7, quiet_minutes=15)

    assert report.imported_count == 1
    assert report.skipped_active_count == 3
    assert store.get_trace("quiet-trace") is not None
    assert store.get_trace("active-trace") is None
    assert store.get_trace("older-in-active-session") is None


@respx.mock
def test_langfuse_idempotent_score_writeback(tmp_path: Path) -> None:
    host = "https://cloud.langfuse.com"
    posted_bodies: list[dict[str, Any]] = []

    def _capture(request: httpx.Request) -> httpx.Response:
        posted_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"id": posted_bodies[-1]["id"]})

    route = respx.post(f"{host}/api/public/scores").mock(side_effect=_capture)

    trace = CanonicalTrace(
        trace_id="tr-1",
        lineage=TraceLineage(source_platform="langfuse", external_trace_id="ext-lf-99"),
        messages=[Message(step_index=0, role="user", content="hi")],
    )
    verdict_v1 = CheckVerdict(
        trace_id="tr-1",
        check_id="refund_policy_check",
        passed=False,
        reason="Refunded at 20 min late.",
        rubric_version=1,
    )
    verdict_v2 = CheckVerdict(
        trace_id="tr-1",
        check_id="refund_policy_check",
        passed=False,
        reason="Refunded at 20 min late.",
        rubric_version=2,
    )

    lf = LangfuseClient(host, "pk", "sk")
    n1 = write_scores_to_langfuse(lf, [verdict_v1], {"tr-1": trace})
    n2 = write_scores_to_langfuse(lf, [verdict_v1], {"tr-1": trace})
    n3 = write_scores_to_langfuse(lf, [verdict_v2], {"tr-1": trace})

    assert n1 == 1 and n2 == 1 and n3 == 1
    assert route.call_count == 3

    expected_v1 = hashlib.sha256(b"ext-lf-99:refund_policy_check:1").hexdigest()[:32]
    assert posted_bodies[0]["id"] == expected_v1
    assert posted_bodies[1]["id"] == expected_v1
    assert posted_bodies[0]["traceId"] == "ext-lf-99"
    assert posted_bodies[0]["value"] == 0.0
    assert posted_bodies[2]["id"] != expected_v1


def test_harnesses_detection_cli_commands_and_json_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Detection
    monkeypatch.setattr(
        "autoeval.harnesses.adapters.shutil.which",
        lambda b: f"/usr/bin/{b}" if b in ("claude", "agy") else None,
    )
    detected = {item["name"]: item for item in detect_available_harnesses()}
    assert set(detected.keys()) == {"claude", "codex", "agy", "copilot", "api", "demo"}
    assert detected["claude"]["available"] is True
    assert detected["agy"]["available"] is True
    assert detected["codex"]["available"] is False
    assert detected["copilot"]["available"] is False
    assert detected["demo"]["available"] is True

    # 2) JSON extraction variations
    assert extract_json_from_output('{"passed": true, "reason": "ok"}') == {"passed": True, "reason": "ok"}
    assert extract_json_from_output('Sure, here is the result:\n```json\n{"findings": [1, 2]}\n```') == {
        "findings": [1, 2]
    }
    assert extract_json_from_output(
        json.dumps({"type": "result", "subtype": "success", "result": '```json\n{"ok": true}\n```'})
    ) == {"ok": True}
    assert extract_json_from_output('Prefix text {"a": 42} trailing') == {"a": 42}
    with pytest.raises(ValueError):
        extract_json_from_output("no json at all")

    # 3) CLI command flags & read-only enforcement
    captured_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout='{"result": "{\\"status\\": \\"ok\\"}"}', stderr="")

    monkeypatch.setattr("autoeval.harnesses.adapters.shutil.which", lambda b: f"/bin/{b}")
    monkeypatch.setattr("autoeval.harnesses.adapters.subprocess.run", _fake_run)

    for cls in (ClaudeCodeHarness, CodexHarness, AgyHarness, CopilotHarness):
        out = cls().run_json("analyze trace")
        assert out == {"status": "ok"}

    assert captured_cmds[0][:2] == ["/bin/claude", "-p"] or captured_cmds[0][:2] == ["claude", "-p"]
    assert "--permission-mode" in captured_cmds[0] and "plan" in captured_cmds[0]
    assert captured_cmds[1][0] in ("/bin/codex", "codex")
    assert captured_cmds[1][1:5] == ["exec", "--sandbox", "read-only", "--skip-git-repo-check"]
    assert "--mode" in captured_cmds[2] and "plan" in captured_cmds[2] and "--disable-slash-commands" in captured_cmds[2]
    assert captured_cmds[3][0] in ("/bin/copilot", "copilot")
    assert captured_cmds[3][1:] == ["-p", "analyze trace"]

    # 4) DemoHarness end-to-end
    demo = build_harness("demo")
    assert demo.is_available() is True
    res = demo.run_json('Discover failure modes: "minutes_late": 20, tool_call: issue_refund')
    assert "findings" in res
    assert any(f["rule_id"] == "unauthorized_early_refund" for f in res["findings"])
