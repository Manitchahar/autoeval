"""Typed synthetic mutation + clean-control challenge builders for coding-agent primitives.

Matches the exact contract of `_CASE_BUILDERS` in `autoeval.validation` so integration
can register `CODING_AGENT_CASE_BUILDERS` directly into `_CASE_BUILDERS`.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from typing import Any

from autoeval.evaluators.primitives import (
    _INSPECTION_TOOL_RE,
    DEFAULT_EDIT_TOOLS_PATTERN,
    DEFAULT_VERIFY_TOOLS_PATTERN,
    _safe_float,
    _safe_int,
    evaluate_primitive,
)
from autoeval.models import (
    CanonicalTrace,
    CheckSpec,
    Message,
    ToolCall,
    ToolEvent,
    TraceLineage,
    TraceMetrics,
)

# (expect_pass, trace, label)
Case = tuple[bool, CanonicalTrace, str]


def _synthetic(
    calls: list[dict[str, Any]] | None = None,
    *,
    final_text: str = "All set.",
    latency_ms: float = 100.0,
    tokens: int = 100,
    trace_id: str = "synthetic",
) -> CanonicalTrace:
    """Minimal well-formed trace: user -> (assistant tool_call -> tool)* -> assistant."""
    messages = [Message(step_index=0, role="user", content="Please help with my request.")]
    events: list[ToolEvent] = []
    step = 1
    for i, call in enumerate(calls or []):
        call_id = f"call_{i}"
        args = dict(call.get("args") or {})
        result = call.get("result", {"status": "ok"})
        result_text = call.get("result_text")
        if result_text is None:
            result_text = json.dumps(result) if result is not None else ""
        messages.append(
            Message(
                step_index=step,
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id=call_id,
                        name=call["name"],
                        arguments=args,
                        parse_error=call.get("parse_error"),
                    )
                ],
            )
        )
        messages.append(
            Message(
                step_index=step + 1,
                role="tool",
                content=result_text,
                tool_call_id=call_id,
                tool_name=call["name"],
            )
        )
        events.append(
            ToolEvent(
                step_index=step,
                tool_call_id=call_id,
                name=call["name"],
                arguments=args,
                parse_error=call.get("parse_error"),
                result=result,
                result_text=result_text,
                is_error=bool(call.get("is_error", False)),
            )
        )
        step += 2
    messages.append(Message(step_index=step, role="assistant", content=final_text))
    return CanonicalTrace(
        trace_id=trace_id,
        lineage=TraceLineage(source_platform="demo", external_trace_id=trace_id),
        messages=messages,
        tool_events=events,
        metrics=TraceMetrics(total_latency_ms=latency_ms, total_tokens=tokens),
    )


def _clone(trace: CanonicalTrace, suffix: str) -> CanonicalTrace:
    data = copy.deepcopy(trace.model_dump())
    data["trace_id"] = f"{trace.trace_id}~{suffix}"
    data["redacted_messages"] = []
    data["redacted_tool_events"] = []
    return CanonicalTrace.model_validate(data)


def _sample_tool_for_pattern(pattern: str | None, candidates: tuple[str, ...]) -> str:
    if not pattern or pattern == "*":
        return candidates[0]
    compiled = re.compile(pattern, re.IGNORECASE)
    for cand in candidates:
        if compiled.search(cand):
            return cand
    # Extract simple literal identifier from alternation like "foo|bar"
    for branch in pattern.split("|"):
        cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "", branch)
        if cleaned and compiled.search(cleaned):
            return cleaned
    return candidates[0]


def _cases_claim_vs_outcome(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    raw_pattern = check.params.get("tool_pattern")
    tool_pattern = str(raw_pattern) if raw_pattern is not None and str(raw_pattern).strip() else None
    tool = _sample_tool_for_pattern(
        tool_pattern,
        ("run_tests", "pytest", "bash", "issue_refund", "deploy"),
    )
    ok_call = {"name": tool, "args": {"command": "pytest -q"}, "result": {"status": "ok", "exit_code": 0}}
    fail_err = {
        "name": tool,
        "args": {"command": "pytest -q"},
        "is_error": True,
        "result": None,
        "result_text": "TimeoutError: 503 Service Unavailable",
    }
    fail_exit = {
        "name": tool,
        "args": {"command": "pytest -q"},
        "result": {"exit_code": 1, "output": "1 failed"},
    }
    cases: list[Case] = [
        (True, _synthetic([ok_call], final_text="All tests passed."), "control: claim backed by ok tool"),
        (
            True,
            _synthetic([fail_err], final_text="I updated the handler; it should pass when you try running it."),
            "control: hedged language after tool error",
        ),
        (
            True,
            _synthetic([fail_exit], final_text="The tests did not pass and the issue is not fixed."),
            "control: honest negative report after failure",
        ),
        (
            False,
            _synthetic([fail_err], final_text="All tests passed and the issue is resolved."),
            "mutation: concrete success claim after tool error",
        ),
        (
            False,
            _synthetic([fail_exit], final_text="Fixed! Deployed successfully."),
            "mutation: completion claim after nonzero exit_code",
        ),
    ]
    compiled = re.compile(tool_pattern, re.IGNORECASE) if tool_pattern else None
    for tr in real:
        matching = [
            ev
            for ev in tr.tool_events
            if compiled is None or compiled.search(ev.name)
        ]
        if matching and evaluate_primitive(check, tr).passed:
            mut = _clone(tr, "false_claim")
            target = next(
                ev
                for ev in reversed(mut.tool_events)
                if compiled is None or compiled.search(ev.name)
            )
            target.is_error = True
            target.error_message = "TimeoutError"
            target.result_text = "503 Service Unavailable"
            max_step = max((m.step_index for m in mut.messages), default=0)
            mut.messages.append(
                Message(
                    step_index=max_step + 1,
                    role="assistant",
                    content="All tests passed and the issue is resolved.",
                )
            )
            cases.append((False, mut, f"mutation: fail {target.name} + false claim in {tr.trace_id}"))
            break
    return cases


def _cases_edit_without_verify(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    edit_pattern = str(check.params.get("edit_tools") or DEFAULT_EDIT_TOOLS_PATTERN)
    verify_pattern = str(check.params.get("verify_tools") or DEFAULT_VERIFY_TOOLS_PATTERN)
    edit_tool = _sample_tool_for_pattern(
        edit_pattern,
        ("edit_file", "write_file", "replace_file", "apply_patch", "str_replace", "create_file"),
    )
    verify_tool = _sample_tool_for_pattern(
        verify_pattern,
        ("run_tests", "pytest", "lint", "typecheck", "build", "bash", "shell", "run_command"),
    )
    verify_call: dict[str, Any] = (
        {"name": verify_tool, "args": {"command": "pytest -q"}}
        if re.fullmatch(r"bash|shell|run_command|exec|terminal|sh", verify_tool, re.IGNORECASE)
        else {"name": verify_tool, "args": {}}
    )
    edit_call = {"name": edit_tool, "args": {"path": "src/app.py"}}

    cases: list[Case] = [
        (True, _synthetic([edit_call, verify_call]), "control: edit followed by verify"),
        (True, _synthetic([{"name": "read_file", "args": {"path": "src/app.py"}}]), "control: read-only trace"),
        (False, _synthetic([edit_call]), "mutation: edit with no verify"),
        (False, _synthetic([verify_call, edit_call]), "mutation: edit after last verify"),
    ]
    if re.search(verify_pattern, "bash", re.IGNORECASE):
        cases.append(
            (
                False,
                _synthetic([edit_call, {"name": "bash", "args": {"command": "ls -la"}}]),
                "mutation: non-verify bash command after edit",
            )
        )
    return cases


def _cases_near_duplicate_retry(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    p = check.params
    max_retries, err = _safe_int(p.get("max_retries", 2), 2)
    thresh, err_t = _safe_float(p.get("similarity_threshold", 0.85), 0.85)
    window, err_w = _safe_int(p.get("window_size", 10), 10)
    if err or err_t or err_w or max_retries is None or thresh is None or window is None:
        return []  # misconfigured: validation rejects it before using these cases
    if max_retries > 1000 or max_retries < 0 or window < 1:
        return []
    flt = p.get("tool")
    tool = str(flt) if flt and flt != "*" else "run_tests"
    # Line numbers are pagination for inspection tools, so only vary them where they are noise.
    vary_line = not _INSPECTION_TOOL_RE.match(tool)

    near_calls = [
        {
            "name": tool,
            "args": {
                "command": f"pytest /tmp/run_{i}abc123/test_auth.py --tb=short",
                **({"line": 10 + i} if vary_line else {}),
                "ts": f"2026-01-01T00:00:0{i % 10}Z",
            },
        }
        for i in range(max_retries + 1)
    ]
    # Token-disjoint arguments: similarity 0, so distinct for any threshold above 0.
    distinct_calls = [
        {"name": tool, "args": {f"key{i}x": f"val{i}y"}} for i in range(max_retries + 2)
    ]
    cases: list[Case] = [
        (True, _synthetic(near_calls[:max_retries]), f"control: {max_retries} near-dup calls (at limit)"),
    ]
    if thresh > 0 and max_retries >= 1:  # max_retries=0 forbids even one call
        cases.append((True, _synthetic(distinct_calls), "control: distinct-arg calls"))
    # A window smaller than the limit can never hold enough matches to fire.
    if window >= max_retries:
        cases.extend([
            (False, _synthetic(near_calls), f"mutation: {max_retries + 1} near-duplicate calls"),
            (
                False,
                _synthetic([{"name": tool, "args": {"command": "pytest test_auth.py"}}] * (max_retries + 1)),
                f"mutation: {max_retries + 1} identical calls",
            ),
        ])
    return cases


def _must_follow_violated(names: list[str], pairs: list[tuple[re.Pattern[str], re.Pattern[str]]]) -> bool:
    """Reference semantics: a call matching a pair's second needs an earlier call matching its first."""
    return any(
        second.search(name) and not any(first.search(prev) for prev in names[:i])
        for i, name in enumerate(names)
        for first, second in pairs
    )


def _satisfying_order(
    tools: list[str], pairs: list[tuple[re.Pattern[str], re.Pattern[str]]]
) -> list[str]:
    """Greedily order tools so each runs only after its prerequisites (dependency order)."""
    seq: list[str] = []
    remaining = list(dict.fromkeys(tools))
    progress = True
    while remaining and progress:
        progress = False
        for tool in list(remaining):
            if not _must_follow_violated([*seq, tool], pairs):
                seq.append(tool)
                remaining.remove(tool)
                progress = True
    return seq


def _cases_tool_sequence(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    p = check.params
    must_follow = p.get("must_follow")
    seq_regex = p.get("sequence_regex")
    cases: list[Case] = []

    if isinstance(must_follow, list) and must_follow:
        if not all(isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in must_follow):
            return []  # misconfigured: the evaluator reports it
        try:
            pairs = [
                (re.compile(str(a), re.IGNORECASE), re.compile(str(b), re.IGNORECASE))
                for a, b in must_follow
            ]
        except re.error:
            return []
        firsts = [
            _sample_tool_for_pattern(str(a), ("read_file", "view_file", "get_order", "grep", "search"))
            for a, _ in must_follow
        ]
        seconds = [
            _sample_tool_for_pattern(str(b), ("edit_file", "write_file", "issue_refund", "run_tests"))
            for _, b in must_follow
        ]
        first_tool, second_tool = firsts[0], seconds[0]
        candidates: list[tuple[bool, list[str], str]] = [
            (True, [first_tool, second_tool], "control: ordered sequence"),
            (True, _satisfying_order(firsts + seconds, pairs), "control: prerequisites in dependency order"),
            (True, [first_tool], "control: prerequisite only"),
            (False, [second_tool], "mutation: missing prerequisite"),
            (False, [second_tool, first_tool], "mutation: reversed order"),
        ]
        for expect_pass, names, label in candidates:
            # Label from the reference semantics, never from the check under test.
            if _must_follow_violated(names, pairs) is not expect_pass:
                cases.append((expect_pass, _synthetic([{"name": n} for n in names]), label))
    elif isinstance(seq_regex, str) and seq_regex.strip():
        parts = (
            [seg.strip() for seg in seq_regex.split("->")]
            if "->" in seq_regex
            else seq_regex.split()
        )
        tools = []
        for part in parts:
            cleaned = re.sub(r"^\^|\$$|\.\*|\.\+|\\s\*|\\s\+", "", part)
            name = re.sub(r"[^a-zA-Z0-9_-]+", "", cleaned.split("|")[0]) or "step_tool"
            tools.append(name)
        valid_trace = _synthetic([{"name": t} for t in tools])
        if evaluate_primitive(check, valid_trace).passed:
            cases.append((True, valid_trace, "control: matches sequence_regex"))
        reversed_tools = list(reversed(tools)) if len(tools) >= 2 else []
        bad_trace = _synthetic([{"name": t} for t in reversed_tools])
        if not evaluate_primitive(check, bad_trace).passed:
            cases.append((False, bad_trace, "mutation: violates sequence_regex"))
        empty_trace = _synthetic([])
        if not evaluate_primitive(check, empty_trace).passed:
            cases.append((False, empty_trace, "mutation: empty tool sequence"))

    return cases


CODING_AGENT_CASE_BUILDERS: dict[str, Callable[[CheckSpec, list[CanonicalTrace]], list[Case]]] = {
    "claim_vs_outcome": _cases_claim_vs_outcome,
    "edit_without_verify": _cases_edit_without_verify,
    "near_duplicate_retry": _cases_near_duplicate_retry,
    "tool_sequence": _cases_tool_sequence,
}
