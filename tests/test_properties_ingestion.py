"""Hypothesis property tests for ingestion, redaction, and SQLite store invariants."""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import pytest
from hypothesis import Phase, example, given, settings
from hypothesis import strategies as st

from autoeval.importers.base import detect_capabilities, extract_tool_events, finalize_trace
from autoeval.importers.jsonl import (
    _parse_timestamp,
    _parse_tool_calls,
    _parse_tool_definitions,
    import_jsonl,
    parse_trace_record,
)
from autoeval.importers.langfuse import (
    LangfuseClient,
    _observations_to_trace,
    import_langfuse,
)
from autoeval.models import (
    CanonicalTrace,
    EvalRunSummary,
    FailureMode,
    Message,
    ReplaySummary,
    ScanSummary,
    ToolCall,
    ToolDefinition,
    ToolEvent,
    TraceCapabilities,
    TraceLineage,
)
from autoeval.redaction import (
    RedactionState,
    RegexRedactor,
    _luhn_valid,
    redact_trace,
    redacted_system_prompt,
)
from autoeval.replay.step_replay import find_replay_step_index
from autoeval.store import AutoEvalStore

EPOCH = datetime(2025, 1, 1, tzinfo=UTC)
FAST_SETTINGS = settings(
    phases=tuple(p for p in Phase if p != Phase.explain),
    max_examples=50,
    deadline=None,
)
IO_SETTINGS = settings(
    phases=tuple(p for p in Phase if p != Phase.explain),
    max_examples=25,
    deadline=None,
)

TEXT = st.text(max_size=25)
SAFE_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="<>@"),
    max_size=20,
)
IDENTIFIER = st.from_regex(r"[a-zA-Z][a-zA-Z0-9_-]{0,12}", fullmatch=True)
JSON_SCALARS = st.none() | st.booleans() | st.integers(-10_000, 10_000) | TEXT
JSON_VALUES = st.recursive(
    JSON_SCALARS,
    lambda children: st.lists(children, max_size=3) | st.dictionaries(TEXT, children, max_size=3),
    max_leaves=8,
)
JSON_OBJECTS = st.dictionaries(IDENTIFIER, JSON_VALUES, max_size=4)
ROLES = st.sampled_from(("system", "user", "assistant", "tool"))

EMAIL = st.integers(1, 999_999).map(lambda n: f"user{n}@example.test")
SSN = st.tuples(st.integers(100, 999), st.integers(10, 99), st.integers(1000, 9999)).map(
    lambda t: f"{t[0]}-{t[1]}-{t[2]}"
)
SECRET = st.one_of(
    IDENTIFIER.map(lambda s: f"sk-{s}-abcdefghijklmno-"),
    st.integers(10**19, 10**20 - 1).map(lambda n: f"ghp_{n}"),
    st.integers(10**19, 10**20 - 1).map(lambda n: f"gho_{n}"),
    st.integers(10**11, 10**12 - 1).map(lambda n: f"pk-lf-{n}"),
    st.integers(10**11, 10**12 - 1).map(lambda n: f"sk-lf-{n}"),
    st.integers(10**19, 10**20 - 1).map(lambda n: f"AIza{n}"),
    st.integers(10**19, 10**20 - 1).map(lambda n: f"Bearer tok_{n}"),
)


@st.composite
def _luhn_cards(draw) -> str:
    length = draw(st.integers(13, 19))
    prefix = draw(st.sampled_from("123456789")) + draw(
        st.text(alphabet="0123456789", min_size=length - 2, max_size=length - 2)
    )
    doubled = (int(d) * 2 for d in prefix[-1::-2])
    checksum = sum(divmod(v, 10)[0] + v % 10 for v in doubled)
    checksum += sum(map(int, prefix[-2::-2]))
    return prefix + str(-checksum % 10)


def _trace(trace_id: str = "trace-0", **fields) -> CanonicalTrace:
    fields.setdefault("lineage", TraceLineage(external_trace_id=trace_id))
    return CanonicalTrace(trace_id=trace_id, **fields)


# =============================================================================
# 1. REDACTION INVARIANTS (RED-1 .. RED-6 + gaps)
# =============================================================================


@FAST_SETTINGS
@example(text="\u00b2" * 16)
@example(text="\u0660\u0661\u0662-\u0663\u0664-\u0665\u0666\u0667\u0668")
@example(text="\u0661\u0662\u0663-\u0664\u0665\u0666-\u0667\u0668\u0669\u0660")
@given(text=st.text(max_size=40))
def test_redaction_total_on_arbitrary_unicode_and_non_ascii_digits(text: str) -> None:
    """RED-2: _luhn_valid and RegexRedactor never crash on Unicode/superscript/Arabic digits."""
    expected_luhn = (
        13 <= len(text) <= 19
        and text.isascii()
        and text.isdigit()
        and sum(
            (int(c) * 2 - 9 if int(c) * 2 > 9 else int(c) * 2) if i % 2 == 1 else int(c)
            for i, c in enumerate(text[::-1])
        )
        % 10
        == 0
    )
    assert _luhn_valid(text) is expected_luhn
    state = RedactionState()
    redacted = RegexRedactor().redact_text(text, state)
    assert isinstance(redacted, str)
    # Non-ASCII digits must never collapse into an empty phone token key.
    assert ("PHONE", "") not in state._value_to_token


@FAST_SETTINGS
@given(
    card=_luhn_cards(),
    phone_digits=st.tuples(st.integers(200, 999), st.integers(200, 999), st.integers(1000, 9999)),
    email=EMAIL,
    secret=SECRET,
    ssn=SSN,
)
def test_redaction_preserves_whitespace_and_normalizes_format_variants(
    card: str,
    phone_digits: tuple[int, int, int],
    email: str,
    secret: str,
    ssn: str,
) -> None:
    """RED-4 & RED-5: Card boundaries keep whitespace; format variants share tokens."""
    redactor = RegexRedactor()
    # Adjacent whitespace must survive card substitution.
    card_line = f"Card {card} next"
    assert redactor.redact_text(card_line, RedactionState()) == "Card <CARD_1> next"

    a, b, c = phone_digits
    p_dash = f"{a}-{b}-{c:04d}"
    p_paren_tight = f"({a}){b}-{c:04d}"
    p_paren_space = f"({a}) {b}-{c:04d}"
    p_dot = f"{a}.{b}.{c:04d}"
    card_dashed = "-".join(card[i : i + 4] for i in range(0, len(card), 4))

    state = RedactionState()
    out = redactor.redact_text(
        f"{p_dash} | {p_paren_tight} | {p_paren_space} | {p_dot} | {card} | {card_dashed} | "
        f"{email} | {email.upper()} | {secret} | {ssn}",
        state,
    )
    assert "<PHONE_1> | <PHONE_1> | <PHONE_1> | <PHONE_1>" in out
    assert "<CARD_1> | <CARD_1>" in out
    assert "<EMAIL_1> | <EMAIL_1>" in out
    assert "<SECRET_1>" in out
    assert "<SSN_1>" in out
    for raw in (p_dash, p_paren_tight, p_paren_space, p_dot, card, card_dashed, email, secret, ssn):
        assert raw not in out


@FAST_SETTINGS
@example(pattern_choice=("NUM", r"\d+"), email="a@b.com", extra="order 99")
@example(pattern_choice=("TAG", r"<[A-Z_]+_\d+>"), email="a@b.com", extra="<TAG_1>")
@example(pattern_choice=("EMPTY", r"a*"), email="a@b.com", extra="bbb")
@given(
    pattern_choice=st.sampled_from(
        (
            ("NUM", r"\d+"),
            ("WORD", r"[A-Z]+"),
            ("TAG", r"<[A-Z_]+_\d+>"),
            ("EMPTY", r"a*"),
            ("ACCT", r"ACCT-[0-9]{4}"),
        )
    ),
    email=EMAIL,
    extra=TEXT,
)
def test_redaction_custom_patterns_protect_placeholders_and_stay_idempotent(
    pattern_choice: tuple[str, str], email: str, extra: str
) -> None:
    """RED-6: Custom patterns never corrupt built-in placeholders or break idempotence."""
    label, pat = pattern_choice
    redactor = RegexRedactor(custom_patterns={label: pat})
    text = f"Contact {email} | {extra} | ACCT-1234"
    once = redactor.redact_text(text, RedactionState())
    assert "<EMAIL_1>" in once
    assert email not in once
    twice = redactor.redact_text(once, RedactionState())
    assert twice == once

    trace = _trace(
        messages=[Message(role="user", content=text)],
        tool_events=[ToolEvent(step_index=0, name="lookup", result={"note": text})],
    )
    t1 = redact_trace(trace, redactor=redactor)
    t2 = redact_trace(t1, redactor=redactor)
    assert t2.redacted_messages == t1.redacted_messages
    assert t2.redacted_tool_events == t1.redacted_tool_events
    assert t2.pii_redacted_count == t1.pii_redacted_count


@FAST_SETTINGS
@given(
    prior_idx=st.integers(1, 5),
    email=EMAIL,
    sys_email=EMAIL,
    ssn=SSN,
    has_messages=st.booleans(),
)
def test_redact_trace_reserves_existing_placeholders_and_redacted_system_prompt(
    prior_idx: int, email: str, sys_email: str, ssn: str, has_messages: bool
) -> None:
    """RED-3: Pre-existing placeholders are reserved; system_prompt is redacted via helper."""
    msgs = (
        [Message(role="user", content=f"Previous <EMAIL_{prior_idx}> and new {email}")]
        if has_messages
        else []
    )
    trace = _trace(
        system_prompt=f"Escalate to {sys_email} (SSN {ssn})",
        messages=msgs,
        tool_events=[ToolEvent(step_index=0, name="t", result={"ssn": ssn})],
    )
    safe = redact_trace(trace)
    if has_messages:
        assert f"<EMAIL_{prior_idx + 1}>" in safe.redacted_messages[0].content
        assert email not in safe.redacted_messages[0].content
    sys_out = redacted_system_prompt(safe)
    assert sys_email not in sys_out
    assert ssn not in sys_out
    assert "<EMAIL_" in sys_out and "<SSN_" in sys_out


# =============================================================================
# 2. STORE INVARIANTS (ST-1 .. ST-4 + gaps)
# =============================================================================


@IO_SETTINGS
@given(
    trace_ids=st.lists(IDENTIFIER, min_size=1, max_size=6),
    platforms=st.lists(st.sampled_from(("jsonl", "langfuse", "demo", "otel")), min_size=2, max_size=2),
    replay_flags=st.lists(st.booleans(), min_size=2, max_size=2),
    offsets=st.lists(st.integers(-12, 14), min_size=2, max_size=2),
)
def test_store_upsert_refreshes_metadata_and_roundtrips(
    trace_ids: list[str],
    platforms: list[str],
    replay_flags: list[bool],
    offsets: list[int],
) -> None:
    """ST-1 & ST-2: Upserts handle in-batch duplicates and refresh SQL filter columns."""
    with TemporaryDirectory() as tmp:
        store = AutoEvalStore(Path(tmp) / "s.db")
        batch1 = [
            _trace(
                tid,
                created_at=EPOCH.replace(tzinfo=timezone(timedelta(hours=offsets[0]))),
                lineage=TraceLineage(source_platform=platforms[0], external_trace_id=tid),
                capabilities=TraceCapabilities(can_replay_step=replay_flags[0]),
            )
            for tid in trace_ids
        ]
        ins1, upd1 = store.upsert_traces(batch1)
        unique_count = len(set(trace_ids))
        assert ins1 == unique_count
        assert ins1 + upd1 == len(batch1)
        assert store.count_traces() == unique_count

        # Second upsert changes platform, replay flag, and created_at.
        batch2 = [
            _trace(
                tid,
                created_at=(EPOCH + timedelta(hours=1)).replace(
                    tzinfo=timezone(timedelta(hours=offsets[1]))
                ),
                lineage=TraceLineage(source_platform=platforms[1], external_trace_id=tid),
                capabilities=TraceCapabilities(can_replay_step=replay_flags[1]),
            )
            for tid in set(trace_ids)
        ]
        ins2, upd2 = store.upsert_traces(batch2)
        assert (ins2, upd2) == (0, unique_count)
        assert store.list_traces(source_platform=platforms[1]) == [
            store.get_trace(t.trace_id) for t in store.list_traces()
        ]
        assert len(store.list_traces(replay_only=True)) == (
            unique_count if replay_flags[1] else 0
        )
        assert store.is_demo() is (platforms[1] == "demo")


@IO_SETTINGS
@example(micro_deltas=[0, 1, 2], offsets=[0, 5, -4], limit=2)
@given(
    micro_deltas=st.lists(st.integers(0, 5), min_size=2, max_size=8, unique=True),
    offsets=st.lists(st.integers(-11, 12), min_size=2, max_size=8),
    limit=st.integers(-2, 10),
)
def test_store_chronological_ordering_mixed_offsets_and_microseconds(
    micro_deltas: list[int], offsets: list[int], limit: int
) -> None:
    """ST-4: Mixed timezone offsets & sub-25us deltas order strictly newest-first."""
    # Insert out of chronological order so insertion order cannot accidentally match.
    items = []
    for i, delta in enumerate(micro_deltas):
        tz = timezone(timedelta(hours=offsets[i % len(offsets)]))
        dt = (EPOCH + timedelta(microseconds=delta)).astimezone(tz)
        items.append((dt.astimezone(UTC), f"t-{delta}", dt))

    with TemporaryDirectory() as tmp:
        store = AutoEvalStore(Path(tmp) / "order.db")
        traces = [_trace(tid, created_at=dt) for _, tid, dt in items]
        store.upsert_traces(traces)

        expected_order = [tid for _, tid, _ in sorted(items, key=lambda x: x[0], reverse=True)]
        actual = [t.trace_id for t in store.list_traces()]
        assert actual == expected_order

        limited = [t.trace_id for t in store.list_traces(limit=limit)]
        assert limited == (expected_order[:limit] if limit > 0 else [])

        # Same sub-25us ordering invariant applies to scans, eval runs, and replay runs.
        for idx, (_, tid, dt) in enumerate(items):
            store.save_scan(
                ScanSummary(
                    scan_id=f"scan-{tid}",
                    created_at=dt,
                    traces_scanned=idx,
                    deterministic_findings=0,
                    llm_findings=0,
                )
            )
            store.save_eval_run(
                EvalRunSummary(
                    run_id=f"eval-{tid}",
                    created_at=dt,
                    prod_traces_evaluated=idx,
                    regression_cases_evaluated=0,
                )
            )
            store.save_replay_run(
                ReplaySummary(
                    replay_id=f"rep-{tid}",
                    created_at=dt,
                    k_trials=1,
                    total_cases=idx,
                    eligible_cases=0,
                )
            )

        assert store.get_latest_scan().scan_id == f"scan-{expected_order[0]}"
        assert store.get_latest_eval_run().run_id == f"eval-{expected_order[0]}"
        assert store.get_latest_replay_run().replay_id == f"rep-{expected_order[0]}"


@IO_SETTINGS
@given(
    scan_count=st.integers(2, 4),
    mode_id=IDENTIFIER,
    names=st.lists(TEXT, min_size=4, max_size=4),
    new_status=st.sampled_from(("pending", "accepted", "dropped", "merged")),
)
def test_store_scan_failure_modes_are_isolated_and_updatable(
    scan_count: int, mode_id: str, names: list[str], new_status: str
) -> None:
    """ST-1: Scans sharing mode_ids never clobber prior scans' failure modes."""
    with TemporaryDirectory() as tmp:
        store = AutoEvalStore(Path(tmp) / "scans.db")
        for i in range(scan_count):
            mode = FailureMode(
                mode_id=mode_id,
                name=names[i],
                description=f"desc-{i}",
                source="llm",
            )
            store.save_scan(
                ScanSummary(
                    scan_id=f"scan-{i}",
                    created_at=EPOCH + timedelta(seconds=i),
                    traces_scanned=1,
                    deterministic_findings=0,
                    llm_findings=1,
                    failure_modes=[mode],
                )
            )
        for i in range(scan_count):
            modes = store.list_failure_modes(f"scan-{i}")
            assert len(modes) == 1
            assert modes[0].name == names[i]

        # Updating mode on scan-0 must not mutate scan-1.
        updated_mode = store.list_failure_modes("scan-0")[0].model_copy(
            update={"status": new_status}
        )
        store.update_failure_mode(updated_mode, "scan-0")
        assert store.list_failure_modes("scan-0")[0].status == new_status
        assert store.list_failure_modes("scan-1")[0].status == "pending"


@IO_SETTINGS
@given(
    cursor=st.none() | IDENTIFIER,
    meta=st.dictionaries(IDENTIFIER, JSON_SCALARS, max_size=4),
)
def test_store_cursor_roundtrip(cursor: str | None, meta: dict) -> None:
    with TemporaryDirectory() as tmp:
        store = AutoEvalStore(Path(tmp) / "cur.db")
        assert store.get_cursor("langfuse") == (None, {})
        store.set_cursor("langfuse", cursor, meta)
        assert store.get_cursor("langfuse") == (cursor, meta)


def test_store_migrates_legacy_single_pk_failure_modes(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE failure_modes (mode_id TEXT PRIMARY KEY, scan_id TEXT NOT NULL, "
            "status TEXT NOT NULL, payload_json TEXT NOT NULL)"
        )
        mode = FailureMode(mode_id="m1", name="n", description="d", source="llm")
        conn.execute(
            "INSERT INTO failure_modes VALUES (?, ?, ?, ?)",
            ("m1", "scan-old", "pending", mode.model_dump_json()),
        )
    conn.close()
    store = AutoEvalStore(path=db)
    assert len(store.list_failure_modes("scan-old")) == 1
    store.save_scan(
        ScanSummary(
            scan_id="scan-new",
            traces_scanned=1,
            deterministic_findings=0,
            llm_findings=0,
            failure_modes=[mode.model_copy(update={"name": "updated"})],
        )
    )
    assert store.list_failure_modes("scan-old")[0].name == "n"
    assert store.list_failure_modes("scan-new")[0].name == "updated"


# =============================================================================
# 3. IMPORTER INVARIANTS — FORMAT EQUIVALENCE, PARALLEL CALLS, HERMES, MALFORMED
# =============================================================================


@FAST_SETTINGS
@given(
    calls=st.lists(
        st.tuples(IDENTIFIER, JSON_OBJECTS, JSON_OBJECTS, st.booleans()),
        min_size=1,
        max_size=5,
    ),
    data=st.data(),
)
def test_parallel_out_of_order_tool_results_are_equivalent_across_formats(
    calls: list[tuple[str, dict, dict, bool]], data
) -> None:
    """Format equivalence: OpenAI Chat, Anthropic Blocks, and Responses API match by call ID."""
    order = data.draw(st.permutations(range(len(calls))), label="result order")
    prepared = [
        (f"call_{i}", name, args, ({**res, "error": "boom"} if is_err else res), is_err)
        for i, (name, args, res, is_err) in enumerate(calls)
    ]

    openai_rec = {
        "id": "eq",
        "messages": [
            {"role": "user", "content": "run"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                    for cid, name, args, _, _ in prepared
                ],
            },
            *[
                {
                    "role": "tool",
                    "tool_call_id": prepared[idx][0],
                    "name": prepared[idx][1],
                    "content": json.dumps(prepared[idx][3]),
                }
                for idx in order
            ],
            {"role": "assistant", "content": "done"},
        ],
    }

    anthropic_rec = {
        "id": "eq",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "run"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": cid, "name": name, "input": args}
                    for cid, name, args, _, _ in prepared
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": prepared[idx][0],
                        "name": prepared[idx][1],
                        "is_error": prepared[idx][4],
                        "content": json.dumps(prepared[idx][3]),
                    }
                    for idx in order
                ],
            },
            {"role": "assistant", "content": "done"},
        ],
    }

    responses_rec = {
        "id": "eq",
        "input": [{"role": "user", "content": "run"}],
        "output": [
            *[
                {
                    "type": "function_call",
                    "call_id": cid,
                    "name": name,
                    "arguments": json.dumps(args),
                }
                for cid, name, args, _, _ in prepared
            ],
            *[
                {
                    "type": "function_call_output",
                    "call_id": prepared[idx][0],
                    "name": prepared[idx][1],
                    "output": json.dumps(prepared[idx][3]),
                }
                for idx in order
            ],
            {"role": "assistant", "content": "done"},
        ],
    }

    traces = [parse_trace_record(rec, 1) for rec in (openai_rec, anthropic_rec, responses_rec)]

    for tr in traces:
        assert [m.step_index for m in tr.messages] == list(range(len(tr.messages)))
        assert tr.capabilities.has_tool_results is True
        actual_core = [
            (ev.tool_call_id, ev.name, ev.arguments, ev.is_error) for ev in tr.tool_events
        ]
        assert actual_core == [
            (cid, name, args, is_err) for cid, name, args, _, is_err in prepared
        ]
        for ev, (_, _, _, res, is_err) in zip(tr.tool_events, prepared):
            if not is_err:
                assert ev.result == res
            else:
                assert "boom" in ev.result_text


@FAST_SETTINGS
@example(
    calls=[
        (
            "write_doc",
            {"text": "literal </tool_call> inside"},
            {"out": "literal </tool_response> here"},
        )
    ],
    parallel_in_one_turn=True,
)
@given(
    calls=st.lists(
        st.tuples(
            IDENTIFIER,
            st.dictionaries(
                IDENTIFIER,
                st.one_of(SAFE_TEXT, st.just("</tool_call>"), st.just("a </tool_response> b")),
                max_size=3,
            ),
            st.dictionaries(
                IDENTIFIER,
                st.one_of(SAFE_TEXT, st.just("</tool_call>"), st.just("x </tool_response> y")),
                max_size=3,
            ),
        ),
        min_size=1,
        max_size=4,
    ),
    parallel_in_one_turn=st.booleans(),
)
def test_hermes_xml_handles_inner_closing_tags_and_parallel_calls(
    calls: list[tuple[str, dict, dict]], parallel_in_one_turn: bool
) -> None:
    """IM-1: Literal </tool_call> or </tool_response> in JSON strings never truncates blocks."""
    conversations: list[dict] = [{"from": "human", "value": "go"}]
    if parallel_in_one_turn:
        call_text = "\n".join(
            f"<tool_call>{json.dumps({'id': f'c-{i}', 'name': name, 'arguments': args})}</tool_call>"
            for i, (name, args, _) in enumerate(calls)
        )
        resp_text = "\n".join(
            f"<tool_response>{json.dumps({'name': name, 'content': res})}</tool_response>"
            for name, _, res in calls
        )
        conversations.append({"from": "gpt", "value": call_text})
        conversations.append({"from": "tool", "value": resp_text})
    else:
        for i, (name, args, res) in enumerate(calls):
            conversations.append(
                {
                    "from": "gpt",
                    "value": f"<tool_call>{json.dumps({'id': f'c-{i}', 'name': name, 'arguments': args})}</tool_call>",
                }
            )
            conversations.append(
                {
                    "from": "tool",
                    "value": f"<tool_response>{json.dumps({'name': name, 'content': res})}</tool_response>",
                }
            )

    tr = parse_trace_record({"id": "hermes", "conversations": conversations}, 1)
    assert [(tc.name, tc.arguments) for m in tr.messages for tc in m.tool_calls] == [
        (name, args) for name, args, _ in calls
    ]
    assert [(ev.tool_call_id, ev.name, ev.arguments) for ev in tr.tool_events] == [
        (f"c-{i}", name, args) for i, (name, args, _) in enumerate(calls)
    ]
    for ev, (_, _, res) in zip(tr.tool_events, calls):
        assert json.loads(ev.result_text) == res


@FAST_SETTINGS
@given(
    names=st.lists(IDENTIFIER, min_size=2, max_size=5, unique=True),
    raw_ids=st.lists(st.sampled_from(("dup", "dup#2", "", "unique")), min_size=1, max_size=5),
)
def test_parallel_calls_without_ids_pair_by_name_and_duplicate_ids_stay_distinct(
    names: list[str], raw_ids: list[str]
) -> None:
    """Missing tool_call_id pairs by name; duplicate call_ids never collide even with '#2'."""
    raw = {
        "id": "no-id",
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": f"id_{i}", "function": {"name": n, "arguments": "{}"}}
                    for i, n in enumerate(names)
                ],
            },
            *[
                {"role": "tool", "name": n, "content": f"res_{n}"}
                for n in reversed(names)
            ],
        ],
    }
    tr = parse_trace_record(raw, 1)
    by_name = {ev.name: ev for ev in tr.tool_events}
    for n in names:
        assert by_name[n].result_text == f"res_{n}"

    parsed_calls = _parse_tool_calls(
        [{"id": cid, "function": {"name": "fn", "arguments": "{}"}} for cid in raw_ids],
        step_idx=0,
    )
    assert len(parsed_calls) == len(raw_ids)
    assert len({c.id for c in parsed_calls}) == len(raw_ids)


@FAST_SETTINGS
@given(
    roles=st.lists(ROLES, max_size=8),
    has_tools=st.booleans(),
    system_prompt=st.sampled_from(("", "Be helpful.")),
)
def test_capability_can_replay_step_matches_find_replay_step_index(
    roles: list[str], has_tools: bool, system_prompt: str
) -> None:
    """IM-4: can_replay_step == (has tool_definitions and find_replay_step_index is not None)."""
    msgs = [Message(role=r, content=f"msg-{i}") for i, r in enumerate(roles)]
    trace = finalize_trace(
        _trace(
            system_prompt=system_prompt,
            messages=msgs,
            tool_definitions=[ToolDefinition(name="lookup")] if has_tools else [],
        )
    )
    assert [m.step_index for m in trace.messages] == (
        list(range(len(msgs))) if len(msgs) > 1 else [0] * len(msgs)
    )
    replay_pos = find_replay_step_index(trace)
    caps = detect_capabilities(trace)
    assert caps is not None
    assert trace.capabilities.can_replay_step == (has_tools and replay_pos is not None)


@FAST_SETTINGS
@given(
    has_msg=st.booleans(),
    has_span=st.booleans(),
    latency=st.floats(0, 5000, allow_nan=False, allow_infinity=False),
)
def test_extract_tool_events_prefers_message_and_enriches_from_span(
    has_msg: bool, has_span: bool, latency: float
) -> None:
    """next_llm_message wins over stale tool_span while preserving span latency."""
    msgs = [
        Message(step_index=0, role="user", content="go"),
        Message(
            step_index=1,
            role="assistant",
            tool_calls=[ToolCall(id="c1", name="lookup", arguments={"q": "1"})],
        ),
    ]
    if has_msg:
        msgs.append(
            Message(step_index=2, role="tool", tool_call_id="c1", tool_name="lookup", content='{"v": 2}')
        )
    spans = (
        [
            ToolEvent(
                step_index=1,
                tool_call_id="c1",
                name="lookup",
                arguments={"q": "1"},
                result={"v": 999},
                latency_ms=latency,
                source="tool_span",
            )
        ]
        if has_span
        else []
    )
    events = extract_tool_events(msgs, span_tool_events=spans)
    assert len(events) == 1
    ev = events[0]
    if has_msg:
        assert ev.source == "next_llm_message"
        assert ev.result == {"v": 2}
        assert ev.latency_ms == (latency if has_span else None)
    elif has_span:
        assert ev.source == "tool_span"
        assert ev.result == {"v": 999}
    else:
        assert ev.source == "inferred"


@FAST_SETTINGS
@example(
    epoch_str="1000000000000",
    tool_calls_val="",
    tool_defs={"name": {"description": "d"}},
    messy_num="oops",
    raw_meta="meta",
    hf_call_id=0,
)
@given(
    epoch_str=st.sampled_from(("1000000000000", "1700000000", "nan", "inf", "not-a-date")),
    tool_calls_val=st.sampled_from(("", "   ", "{bad", None, [{"function": {"arguments": "{bad"}}])),
    tool_defs=st.one_of(
        st.just({"name": {"description": "a tool literally called name"}}),
        st.just('{"broken": '),
        st.just([{"name": "ok", "parameters": "not-json"}]),
    ),
    messy_num=st.sampled_from((True, False, None, "oops", "nan", "inf", "12.5", 42)),
    raw_meta=st.one_of(st.none(), TEXT, st.lists(st.integers(), max_size=2), JSON_OBJECTS),
    hf_call_id=st.one_of(st.none(), st.integers(0, 99), TEXT),
)
def test_malformed_record_fields_never_crash_parser(
    epoch_str: str,
    tool_calls_val,
    tool_defs,
    messy_num,
    raw_meta,
    hf_call_id,
) -> None:
    """Messy scalars, malformed tool calls, and odd tool schemas never crash parse_trace_record."""
    dt = _parse_timestamp(epoch_str)
    assert dt.tzinfo is not None
    if epoch_str == "1000000000000":
        assert dt.year == 2001

    defs = _parse_tool_definitions(tool_defs)
    if isinstance(tool_defs, dict):
        assert [d.name for d in defs] == ["name"]

    raw = {
        "id": 99,
        "created_at": epoch_str,
        "latency_ms": messy_num,
        "cost_usd": messy_num,
        "usage": {"prompt_tokens": messy_num, "total_tokens": messy_num},
        "tags": ["a", 1, None, {"bad": 1}],
        "metadata": raw_meta,
        "tools": tool_defs,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,SECRET_B64"}},
                    {"type": "text", "text": "hello"},
                ],
            },
            {"role": "assistant", "content": "", "tool_calls": tool_calls_val},
        ],
    }
    tr = parse_trace_record(raw, 1)
    assert math.isfinite(tr.metrics.total_latency_ms)
    assert math.isfinite(tr.metrics.cost_usd)
    assert "SECRET_B64" not in tr.messages[0].content
    assert "[image_url]" in tr.messages[0].content
    if tool_calls_val in ("", "   ", None):
        assert tr.messages[1].tool_calls == []
    else:
        assert len(tr.messages[1].tool_calls) == 1

    # HF conversations with integer/arbitrary tool_call_id must not crash Pydantic.
    hf = {
        "id": "hf-messy",
        "conversations": [
            {"from": "function_call", "value": json.dumps({"id": hf_call_id, "name": "fn", "arguments": "{}"})},
            {"from": "observation", "tool_call_id": hf_call_id, "value": "ok"},
        ],
    }
    hf_tr = parse_trace_record(hf, 1)
    assert len(hf_tr.tool_events) == 1


@IO_SETTINGS
@given(
    valid_count=st.integers(0, 4),
    bad_kinds=st.lists(
        st.sampled_from(("bad_json", "array_line", "scalar_line", "empty_obj", "bad_native")),
        min_size=1,
        max_size=5,
    ),
    use_bom=st.booleans(),
    dup_first=st.booleans(),
)
def test_import_jsonl_tolerates_malformed_lines_and_preserves_counts(
    valid_count: int, bad_kinds: list[str], use_bom: bool, dup_first: bool
) -> None:
    """Malformed lines/records are skipped with warnings; report counts stay consistent."""
    lines: list[str] = []
    for i in range(valid_count):
        lines.append(
            json.dumps(
                {
                    "id": f"good-{i}",
                    "session_id": f"sess-{i % 2}",
                    "messages": [
                        {"role": "user", "content": f"hi {i}"},
                        {"role": "assistant", "content": f"yo {i}"},
                    ],
                }
            )
        )
    if dup_first and valid_count > 0:
        lines.append(lines[0])
    for kind in bad_kinds:
        if kind == "bad_json":
            lines.append("{not valid json")
        elif kind == "array_line":
            lines.append("[1, 2, 3]")
        elif kind == "scalar_line":
            lines.append("42")
        elif kind == "empty_obj":
            lines.append(json.dumps({"id": "no-msgs"}))
        else:
            lines.append(
                json.dumps(
                    {
                        "trace_id": "bad-native",
                        "lineage": {"source_platform": "jsonl", "external_trace_id": "x"},
                        "messages": [{"role": "invalid_role", "content": "hi"}],
                    }
                )
            )

    text = ("\ufeff" if use_bom else "") + "\n".join(lines) + "\n"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "mixed.jsonl"
        path.write_text(text, encoding="utf-8")
        store = AutoEvalStore(root=root)
        report = import_jsonl(path, store)
        assert store.count_traces() == valid_count
        assert report.imported_count == valid_count
        assert report.skipped_duplicate_count == (1 if (dup_first and valid_count > 0) else 0)
        assert report.replay_capable_count + report.eval_only_count == valid_count
        assert any("Skipped" in w for w in report.warnings)


# =============================================================================
# 4. LANGFUSE IMPORTER INVARIANTS (IM-2, IM-3 + robustness)
# =============================================================================


@IO_SETTINGS
@example(cursors=["c1", "c1"], empty_end=False)
@example(cursors=["c1", ""], empty_end=True)
@given(
    cursors=st.lists(st.sampled_from(("c1", "c2", "")), min_size=1, max_size=5),
    empty_end=st.booleans(),
)
def test_langfuse_pagination_stops_on_empty_none_and_cyclic_cursors(
    cursors: list[str], empty_end: bool
) -> None:
    """IM-2: Pagination always terminates on None, empty string, or repeated cursor."""
    pages_sent = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal pages_sent
        idx = pages_sent
        pages_sent += 1
        next_cur = (None if empty_end and idx == len(cursors) - 1 else cursors[idx]) if idx < len(cursors) else None
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": f"obs-{idx}",
                        "traceId": f"tr-{idx}",
                        "type": "GENERATION",
                        "startTime": EPOCH.isoformat(),
                        "input": [{"role": "user", "content": "hi"}],
                        "output": {"role": "assistant", "content": "ok"},
                    }
                ],
                "meta": {"cursor": next_cur},
            },
        )

    with (
        TemporaryDirectory() as tmp,
        httpx.Client(transport=httpx.MockTransport(handle)) as http,
    ):
        store = AutoEvalStore(Path(tmp) / "lf.db")
        client = LangfuseClient("https://langfuse.example", "", "", client=http)
        report = import_langfuse(store, client, quiet_minutes=0)
        assert pages_sent <= len(cursors) + 1
        assert report.imported_count == pages_sent
        assert store.get_cursor("langfuse")[0] is None


def test_langfuse_cursor_not_committed_if_upsert_fails(tmp_path: Path) -> None:
    """IM-2: Crash during upsert_traces must not advance Langfuse watermark/cursor."""
    store = AutoEvalStore(tmp_path / "lf.db")
    store.set_cursor("langfuse", "prev-cur", {"latest_timestamp": EPOCH.isoformat()})

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "obs-1",
                        "traceId": "tr-1",
                        "type": "GENERATION",
                        "startTime": (EPOCH + timedelta(hours=1)).isoformat(),
                        "input": [{"role": "user", "content": "hi"}],
                        "output": {"role": "assistant", "content": "ok"},
                    }
                ],
                "meta": {"cursor": None},
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(handle)) as http,
        patch.object(store, "upsert_traces", side_effect=RuntimeError("disk full")),
    ):
        client = LangfuseClient("https://langfuse.example", "", "", client=http)
        with pytest.raises(RuntimeError, match="disk full"):
            import_langfuse(store, client, quiet_minutes=0)

    assert store.get_cursor("langfuse") == ("prev-cur", {"latest_timestamp": EPOCH.isoformat()})


@IO_SETTINGS
@given(
    early_age_min=st.integers(30, 120),
    late_age_min=st.integers(1, 10),
    completed_age_min=st.integers(20, 90),
)
def test_langfuse_quiet_window_watermark_never_drops_early_observations(
    early_age_min: int, late_age_min: int, completed_age_min: int
) -> None:
    """IM-2: Active trace skipped in poll 1 retains its earliest obs timestamp for poll 2."""
    now = datetime.now(UTC)
    t_early = now - timedelta(minutes=early_age_min)
    t_late = now - timedelta(minutes=late_age_min)
    t_done = now - timedelta(minutes=completed_age_min)

    all_obs = [
        {
            "id": "obs-active-1",
            "traceId": "active-tr",
            "type": "GENERATION",
            "startTime": t_early.isoformat(),
            "endTime": t_early.isoformat(),
            "input": [{"role": "user", "content": "turn 1"}],
            "output": {"role": "assistant", "content": "working"},
        },
        {
            "id": "obs-active-2",
            "traceId": "active-tr",
            "type": "GENERATION",
            "startTime": t_late.isoformat(),
            "endTime": t_late.isoformat(),
            "input": [
                {"role": "user", "content": "turn 1"},
                {"role": "assistant", "content": "working"},
                {"role": "user", "content": "turn 2"},
            ],
            "output": {"role": "assistant", "content": "done"},
        },
        {
            "id": "obs-done",
            "traceId": "done-tr",
            "type": "GENERATION",
            "startTime": t_done.isoformat(),
            "endTime": t_done.isoformat(),
            "input": [{"role": "user", "content": "hi"}],
            "output": {"role": "assistant", "content": "bye"},
        },
    ]

    seen_from: list[str | None] = []

    def handle(request: httpx.Request) -> httpx.Response:
        from_param = request.url.params.get("fromStartTime")
        seen_from.append(from_param)
        cutoff = datetime.fromisoformat(from_param) if from_param else datetime.min.replace(tzinfo=UTC)
        filtered = [o for o in all_obs if datetime.fromisoformat(o["endTime"]) >= cutoff]
        return httpx.Response(200, json={"data": filtered, "meta": {"cursor": None}})

    with (
        TemporaryDirectory() as tmp,
        httpx.Client(transport=httpx.MockTransport(handle)) as http,
    ):
        store = AutoEvalStore(Path(tmp) / "wf.db")
        client = LangfuseClient("https://langfuse.example", "", "", client=http)
        r1 = import_langfuse(store, client, quiet_minutes=15)
        assert r1.imported_count == 1
        assert r1.skipped_active_count == 1
        _, meta = store.get_cursor("langfuse")
        assert datetime.fromisoformat(meta["latest_timestamp"]) <= t_early

        # Poll 2 once quiet window clears (quiet_minutes=0) must recover BOTH turns of active-tr.
        r2 = import_langfuse(store, client, quiet_minutes=0)
        assert r2.imported_count == 1
        active_tr = store.get_trace("active-tr")
        assert active_tr is not None
        assert [m.content for m in active_tr.messages] == [
            "turn 1",
            "working",
            "turn 2",
            "done",
        ]


@FAST_SETTINGS
@given(
    messy_num=st.sampled_from((True, False, None, "oops", "nan", "inf", -5.0, 1.5)),
    obs_id=st.one_of(IDENTIFIER, st.integers(1, 999)),
    email=EMAIL,
)
def test_langfuse_observations_to_trace_handles_messy_scalars_and_redacts_pii(
    messy_num, obs_id, email: str
) -> None:
    observations = [
        {
            "id": obs_id,
            "type": "GENERATION",
            "startTime": EPOCH.isoformat(),
            "latency": messy_num,
            "calculatedTotalCost": messy_num,
            "usage": {"input": messy_num, "output": messy_num, "total": messy_num},
            "input": [{"role": "user", "content": f"my email is {email}"}],
            "output": {"role": "assistant", "content": "noted"},
        },
        {
            "id": 1000,
            "parentObservationId": obs_id,
            "type": "TOOL",
            "name": "lookup",
            "startTime": (EPOCH + timedelta(seconds=1)).isoformat(),
            "input": {"email": email},
            "output": {"ok": True},
        },
    ]
    tr = _observations_to_trace("lf-messy", observations)
    assert math.isfinite(tr.metrics.total_latency_ms)
    assert math.isfinite(tr.metrics.cost_usd)
    assert email not in json.dumps(
        tr.model_dump(mode="json", include={"redacted_messages", "redacted_tool_events"})
    )
