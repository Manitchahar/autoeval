"""Real-world trace-format ingestion: multi-tool support, RAG, coding agents.

Synthetic local traces only. Every test asserts pairing/content that the old
parser silently dropped, mis-mapped, or crashed on.
"""

from __future__ import annotations

import json
from pathlib import Path

from autoeval.importers.jsonl import import_jsonl, parse_trace_record
from autoeval.store import AutoEvalStore

TOOLS = [
    {"type": "function", "function": {"name": "get_order", "description": "order", "parameters": {"type": "object"}}},
    {"type": "function", "function": {"name": "issue_refund", "description": "refund", "parameters": {"type": "object"}}},
]


def _events(trace):
    return {e.tool_call_id: e for e in trace.tool_events}


# --- OpenAI chat: parallel calls, results out of order -----------------------

def test_parallel_tool_results_pair_by_id_not_position() -> None:
    raw = {
        "id": "sup-1", "tools": TOOLS,
        "messages": [
            {"role": "developer", "content": "Be terse."},
            {"role": "user", "content": "Order late, refund me"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "get_order", "arguments": '{"order_id": "ORD-1"}'}},
                {"id": "call_b", "type": "function", "function": {"name": "issue_refund", "arguments": '{"order_id": "ORD-1", "amount": 20}'}},
            ]},
            # Results deliberately reversed vs call order.
            {"role": "tool", "tool_call_id": "call_b", "name": "issue_refund", "content": '{"ok": true}'},
            {"role": "tool", "tool_call_id": "call_a", "name": "get_order", "content": '{"minutes_late": 50}'},
            {"role": "assistant", "content": "Refunded."},
        ],
    }
    tr = parse_trace_record(raw, 1)
    assert tr.messages[0].role == "system"  # developer must not become "user"
    ev = _events(tr)
    assert ev["call_a"].result == {"minutes_late": 50}
    assert ev["call_b"].result == {"ok": True}
    assert ev["call_a"].arguments == {"order_id": "ORD-1"}


def test_parallel_results_without_ids_pair_by_name() -> None:
    raw = {"id": "sup-2", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "function": {"name": "search_docs", "arguments": "{}"}},
            {"id": "c2", "function": {"name": "fetch_url", "arguments": "{}"}},
        ]},
        {"role": "tool", "name": "fetch_url", "content": "page body"},
        {"role": "tool", "name": "search_docs", "content": "doc hit"},
    ]}
    ev = _events(parse_trace_record(raw, 1))
    assert ev["c2"].result_text == "page body"
    assert ev["c1"].result_text == "doc hit"


def test_single_dict_tool_calls_and_string_message_preserved() -> None:
    raw = {"id": "x", "messages": [
        "plain string turn",
        {"role": "assistant", "tool_calls": {"id": "solo", "function": {"name": "ping", "arguments": "{}"}}},
        {"role": "tool", "tool_call_id": "solo", "content": "pong"},
    ]}
    tr = parse_trace_record(raw, 1)
    assert tr.messages[0].content == "plain string turn"
    assert _events(tr)["solo"].name == "ping"


# --- Anthropic / coding-agent blocks -----------------------------------------

def test_anthropic_tool_use_and_tool_result_blocks_pair_and_flag_error() -> None:
    raw = {"id": "code-1", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "fix the test"}]},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_1", "name": "run_tests", "input": {"path": "tests/"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": True,
             "content": [{"type": "text", "text": "3 failed"}]},
        ]},
        {"role": "assistant", "content": "Looking into the failures."},
    ]}
    tr = parse_trace_record(raw, 1)
    assert tr.messages[1].tool_calls[0].arguments == {"path": "tests/"}
    assert tr.messages[2].role == "tool" and tr.messages[2].tool_call_id == "toolu_1"
    ev = _events(tr)["toolu_1"]
    assert ev.name == "run_tests" and ev.is_error is True and "3 failed" in ev.result_text


def test_responses_api_function_call_and_output_items() -> None:
    raw = {"id": "rag-1", "input": [{"role": "user", "content": "docs?"}], "output": [
        {"type": "function_call", "call_id": "call_9", "name": "search", "arguments": '{"q": "returns"}'},
        {"type": "function_call_output", "call_id": "call_9", "output": [{"type": "input_text", "text": "30-day policy"}]},
    ]}
    tr = parse_trace_record(raw, 1)
    ev = _events(tr)["call_9"]
    assert ev.name == "search" and ev.arguments == {"q": "returns"}
    assert "30-day policy" in ev.result_text


# --- Content blocks (RAG) -----------------------------------------------------

def test_content_blocks_flatten_without_dumping_media_or_repr() -> None:
    raw = {"id": "rag-2", "messages": [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "input_text", "text": "What does this chart say?"},
            {"type": "text", "text": None},
            {"type": "refusal", "refusal": "cannot help"},
        ]},
    ]}
    content = parse_trace_record(raw, 1).messages[0].content
    assert "[image_url]" in content and "base64" not in content
    assert "What does this chart say?" in content and "cannot help" in content
    assert "None" not in content and "{'" not in content  # no str(dict) repr leakage


# --- Malformed calls must stay visible ---------------------------------------

def test_malformed_arguments_and_missing_name_are_preserved_not_dropped() -> None:
    raw = {"id": "bad-1", "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [
            {"id": "ok", "function": {"name": "get_order", "arguments": "{not json"}},
            {"id": "noname", "function": {"arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "ok", "content": "Error: boom"},
        {"role": "tool", "tool_call_id": "noname", "content": "done"},
    ]}
    tr = parse_trace_record(raw, 1)
    calls = tr.messages[1].tool_calls
    assert len(calls) == 2  # neither call silently dropped
    assert calls[0].parse_error and "JSONDecodeError" in calls[0].parse_error
    assert calls[1].name == "unknown_tool" and "missing name" in (calls[1].parse_error or "")
    assert _events(tr)["ok"].is_error is True  # tool failure not hidden


def test_duplicate_parallel_call_ids_get_distinct_ids() -> None:
    raw = {"id": "dup-1", "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [
            {"id": "same", "function": {"name": "ping", "arguments": "{}"}},
            {"id": "same", "function": {"name": "ping", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "same", "content": "one"},
        {"role": "tool", "tool_call_id": "same", "content": "two"},
    ]}
    ids = [c.id for c in parse_trace_record(raw, 1).messages[1].tool_calls]
    assert len(set(ids)) == 2


def test_hermes_malformed_tool_call_text_is_not_stripped() -> None:
    raw = {"id": "h-1", "conversations": [
        {"from": "human", "value": "run it"},
        {"from": "gpt", "value": "trying <tool_call>{broken json</tool_call> now"},
    ]}
    msgs = parse_trace_record(raw, 1).messages
    assert "<tool_call>{broken json</tool_call>" in msgs[-1].content


def test_orphan_tool_result_is_preserved_as_event() -> None:
    raw = {"id": "orphan", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "ghost", "name": "search", "content": "stale hit"},
    ]}
    ev = parse_trace_record(raw, 1).tool_events
    assert len(ev) == 1 and ev[0].name == "search" and ev[0].result_text == "stale hit"


# --- Scalar-field robustness --------------------------------------------------

def test_messy_scalars_do_not_crash_or_misreport() -> None:
    raw = {
        "id": 42, "session_id": 7, "tags": "support", "metadata": "exported-by-crm",
        "created_at": "1700000000", "latency_ms": "12.5", "usage": {"prompt_tokens": "100", "total_tokens": "oops"},
        "messages": [
            {"role": "user", "content": "hi", "step_index": "zero"},
            {"role": "assistant", "content": "hello", "step_index": None},
        ],
    }
    tr = parse_trace_record(raw, 1)
    assert tr.trace_id == "42" and tr.session_id == "7"
    assert tr.tags == ["support"] and tr.metadata == {"value": "exported-by-crm"}
    assert tr.metrics.input_tokens == 100 and tr.metrics.total_tokens == 100
    assert tr.metrics.total_latency_ms == 12.5
    assert tr.created_at.year == 2023  # epoch string parsed, not replaced with "now"
    assert [m.step_index for m in tr.messages] == [0, 1]


# --- File-level malformed input ----------------------------------------------

def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_bad_lines_skipped_with_warning_good_lines_imported(tmp_path: Path) -> None:
    good = {"id": "good-1", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    bad_native = {"trace_id": "bad-native", "lineage": {"source_platform": "jsonl", "external_trace_id": "x"},
                  "messages": [{"role": "nonsense", "content": "hi"}]}
    text = "\ufeff" + "\n".join([  # BOM as produced by Windows exporters
        json.dumps(good), "{not json", json.dumps(["a", "list"]), json.dumps(bad_native), "",
    ]) + "\n"
    store = AutoEvalStore(root=tmp_path)
    report = import_jsonl(_write(tmp_path / "mixed.jsonl", text), store)
    assert report.imported_count == 1
    assert store.get_trace("good-1") is not None
    assert any("Skipped 3 malformed" in w for w in report.warnings)


def test_pretty_printed_single_object_and_array_files(tmp_path: Path) -> None:
    one = {"id": "pretty-1", "messages": [{"role": "user", "content": "hi"}]}
    store = AutoEvalStore(root=tmp_path)
    r1 = import_jsonl(_write(tmp_path / "one.json", json.dumps(one, indent=2)), store)
    assert r1.imported_count == 1 and store.get_trace("pretty-1") is not None

    arr = [{"id": "arr-1", "messages": [{"role": "user", "content": "a"}]}, 5]
    r2 = import_jsonl(_write(tmp_path / "arr.json", json.dumps(arr)), store)
    assert r2.imported_count == 1
    assert any("Skipped 1 malformed" in w for w in r2.warnings)
