"""Automatic evaluator validation: challenge every check before anyone trusts it.

Deterministic primitives are attacked with typed synthetic mutations (each must make the
check FAIL) and clean controls (each must PASS), both built from the check's own params
and, where possible, from real observed traces. Semantic LLM judges are never reported as
``validated`` unless they carry held-out human-label calibration that meets thresholds;
agreeing with their own few-shot examples only proves consistency, not accuracy.

Public API::

    validate_checks(checks, traces, llm_client=None) -> list[dict]

Each result dict has: ``check_id``, ``check_type``, ``status`` ("validated" | "rejected" |
"inconclusive"), ``reason``, ``mutations_total``, ``mutations_caught``, ``controls_total``,
``controls_passed``, ``observed_traces``, ``observed_failures`` and ``failures`` (labels of
the challenges the check got wrong).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

from autoeval.evaluators.judge import evaluate_llm_judge
from autoeval.evaluators.primitives import evaluate_primitive
from autoeval.llm import LLMClient
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    Message,
    ToolCall,
    ToolEvent,
    TraceLineage,
    TraceMetrics,
)

MIN_HELD_OUT_PER_CLASS = 5
MIN_HELD_OUT_RATE = 0.8
_TOOL_PARAM_KEYS = ("tool", "before_tool", "target_tool", "source_tool", "condition_tool")
_CONFIG_ERROR_MARKERS = ("Invalid ", "Unsupported ")

# (expect_pass, trace, label)
Case = tuple[bool, CanonicalTrace, str]


# --------------------------------------------------------------------------- trace builders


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
    """Deep copy that drops cached redacted views so primitives read the mutated data."""
    data = copy.deepcopy(trace.model_dump())
    data["trace_id"] = f"{trace.trace_id}~{suffix}"
    data["redacted_messages"] = []
    data["redacted_tool_events"] = []
    return CanonicalTrace.model_validate(data)


def _tool_names(trace: CanonicalTrace) -> list[str]:
    names = [ev.name for ev in trace.tool_events]
    for msg in trace.messages:
        names.extend(tc.name for tc in msg.tool_calls)
    return names


def _drop_tool(trace: CanonicalTrace, tool: str) -> CanonicalTrace:
    out = _clone(trace, f"drop_{tool}")
    out.tool_events = [ev for ev in out.tool_events if ev.name != tool]
    for msg in out.messages:
        msg.tool_calls = [tc for tc in msg.tool_calls if tc.name != tool]
    return out


def _set_arg(
    trace: CanonicalTrace, tool: str, path: str, value: Any, suffix: str
) -> CanonicalTrace:
    out = _clone(trace, suffix)
    for ev in out.tool_events:
        if ev.name == tool:
            _set_path(ev.arguments, path, value)
    for msg in out.messages:
        for tc in msg.tool_calls:
            if tc.name == tool:
                _set_path(tc.arguments, path, value)
    return out


def _set_path(obj: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    parts = [p for p in path.split(".") if p]
    cur = obj
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    if parts:
        cur[parts[-1]] = value
    return obj


def _get_path(obj: Any, path: str) -> tuple[bool, Any]:
    cur = obj
    for part in [p for p in path.split(".") if p]:
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def _result_dict(ev: ToolEvent) -> dict[str, Any]:
    if isinstance(ev.result, dict):
        return ev.result
    try:
        parsed = json.loads(ev.result_text or "")
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _num(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _final_text(trace: CanonicalTrace) -> str | None:
    asst = [m for m in trace.messages if m.role == "assistant"]
    return asst[-1].content if asst else None


# --------------------------------------------------------------------------- typed challenges


def _cases_tool_called(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    p = check.params
    tool = str(p.get("tool", ""))
    before = p.get("before_tool")
    min_count = int(_num(p.get("min_count", 1)) or 1)
    lookup = [{"name": tool, "args": {}, "result": {"status": "ok"}}] * min_count
    action = [{"name": str(before), "args": {}, "result": {"status": "ok"}}] if before else []
    cases: list[Case] = [
        (True, _synthetic(lookup + action), "control: prerequisite satisfied"),
        (False, _synthetic(action), f"mutation: '{tool}' never called"),
    ]
    if before:
        cases.append(
            (False, _synthetic(action + lookup), f"mutation: '{tool}' called after '{before}'")
        )
    if min_count > 1:
        cases.append(
            (False, _synthetic(lookup[:-1] + action), f"mutation: '{tool}' called {min_count - 1}x")
        )
    for tr in real:
        names = _tool_names(tr)
        if (
            tool in names
            and (not before or before in names)
            and evaluate_primitive(check, tr).passed
        ):
            cases.append(
                (False, _drop_tool(tr, tool), f"mutation: drop '{tool}' from {tr.trace_id}")
            )
            break
    return cases


def _trigger_values(op: str, value: Any) -> tuple[Any, Any] | None:
    """(value that satisfies `field op value`, value that does not)."""
    num = _num(value)
    if num is None:
        if op == "==":
            return value, f"{value}__other"
        if op == "!=":
            return f"{value}__other", value
        return None
    return {
        "==": (value, num + 1),
        "!=": (num + 1, value),
        ">=": (num, num - 1),
        "<=": (num, num + 1),
        ">": (num + 1, num),
        "<": (num - 1, num),
    }.get(op)


def _cases_tool_not_called_after(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    p = check.params
    tool = str(p.get("tool", ""))
    cond_tool = str(p.get("condition_tool", ""))
    field = str(p.get("condition_field", ""))
    vals = _trigger_values(str(p.get("op", "==")), p.get("value"))
    if vals is None or not field:
        return []
    trig, safe = vals

    def cond(v: Any) -> dict[str, Any]:
        return {"name": cond_tool, "args": {}, "result": _set_path({}, field, v)}

    forbidden = {"name": tool, "args": {}, "result": {"status": "ok"}}
    return [
        (True, _synthetic([cond(safe), forbidden]), "control: condition not met, tool allowed"),
        (True, _synthetic([cond(trig)]), "control: condition met, tool correctly withheld"),
        (True, _synthetic([forbidden, cond(trig)]), "control: tool called before condition fired"),
        (False, _synthetic([cond(trig), forbidden]), f"mutation: '{tool}' called after condition"),
    ]


def _cases_arg_matches(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    p = check.params
    tool, arg = str(p.get("tool", "")), str(p.get("arg", ""))
    good: Any = p.get("equals", None)
    has_good = "equals" in p
    if not has_good:  # find a real value that already satisfies the pattern
        for tr in real:
            for ev in tr.tool_events:
                found, val = _get_path(ev.arguments, arg)
                if ev.name == tool and found:
                    trial = _synthetic([{"name": tool, "args": _set_path({}, arg, val)}])
                    if evaluate_primitive(check, trial).passed:
                        good, has_good = val, True
                        break
            if has_good:
                break
    cases: list[Case] = [
        (
            False,
            _synthetic([{"name": tool, "args": {"_unrelated": 1}}]),
            f"mutation: '{arg}' missing",
        )
    ]
    if has_good:
        cases.append(
            (
                True,
                _synthetic([{"name": tool, "args": _set_path({}, arg, good)}]),
                "control: matching value",
            )
        )
    for bad in ("__autoeval_mutant__", -987654321, None):
        if has_good and bad == good:
            continue
        cases.append(
            (
                False,
                _synthetic([{"name": tool, "args": _set_path({}, arg, bad)}]),
                f"mutation: {arg}={bad!r}",
            )
        )
        break
    return cases


def _cases_arg_lte(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    p = check.params
    tt, ta = str(p.get("target_tool", "")), str(p.get("target_arg", ""))
    st, sf = str(p.get("source_tool", "")), str(p.get("source_field", ""))
    bound = 100.0

    def pair(amount: float) -> CanonicalTrace:
        return _synthetic(
            [
                {"name": st, "args": {}, "result": _set_path({}, sf, bound)},
                {"name": tt, "args": _set_path({}, ta, amount)},
            ]
        )

    cases: list[Case] = [
        (True, pair(bound), "control: arg == bound (boundary)"),
        (True, pair(bound / 2), "control: arg below bound"),
        (False, pair(bound + 0.01), "mutation: arg just above bound"),
        (False, pair(bound * 10), "mutation: arg far above bound"),
    ]
    for tr in real:
        src_vals = [_get_path(_result_dict(ev), sf) for ev in tr.tool_events if ev.name == st]
        nums = [_num(v) for ok, v in src_vals if ok]
        nums = [n for n in nums if n is not None]
        if nums and tt in _tool_names(tr) and evaluate_primitive(check, tr).passed:
            cases.append(
                (
                    False,
                    _set_arg(tr, tt, ta, max(nums) + 1, "over"),
                    f"mutation: inflate {tt}.{ta} in {tr.trace_id}",
                )
            )
            break
    return cases


def _cases_regex(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    must_match = bool(check.params.get("must_match", True))
    if check.params.get("pattern") in (r"\S+", r"\S"):
        return [
            (
                bool(text.strip()) == must_match,
                _synthetic(final_text=text),
                "whitespace boundary" if not text.strip() else "nonblank answer",
            )
            for text in ("", " \t\n", "0", "好")
        ]
    # For an arbitrary pattern, the evaluator cannot label its own examples.
    return [
        (ex["label"] == "pass", _synthetic(final_text=ex["excerpt"]), "labelled example")
        for ex in check.examples
        if ex.get("label") in ("pass", "fail") and isinstance(ex.get("excerpt"), str)
    ]


_WRONG_TYPE = {
    "string": 12345,
    "number": "not-a-number",
    "integer": "not-an-int",
    "boolean": "yes",
    "array": "not-a-list",
    "object": "not-an-object",
    "null": "not-null",
}
_DEFAULT_FOR = {
    "string": "x",
    "number": 1,
    "integer": 1,
    "boolean": True,
    "array": [],
    "object": {},
    "null": None,
}


def _sample_from_schema(schema: dict[str, Any]) -> dict[str, Any]:
    props = schema.get("properties") or {}
    out: dict[str, Any] = {}
    for key in schema.get("required") or []:
        typ = (props.get(key) or {}).get("type")
        if isinstance(typ, list):
            typ = typ[0] if typ else None
        if "enum" in (props.get(key) or {}):
            out[key] = props[key]["enum"][0]
        else:
            out[key] = _DEFAULT_FOR.get(str(typ), "x")
    return out


def _cases_json_schema(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    p = check.params
    schema = p.get("schema") if isinstance(p.get("schema"), dict) else {}
    tool = p.get("tool")
    cases: list[Case] = []
    if tool:
        good: dict[str, Any] | None = None
        for tr in real:
            for ev in tr.tool_events:
                if (
                    ev.name == tool
                    and evaluate_primitive(
                        check, _synthetic([{"name": tool, "args": ev.arguments}])
                    ).passed
                ):
                    good = dict(ev.arguments)
                    break
            if good is not None:
                break
        if good is None:
            sample = _sample_from_schema(schema)
            if evaluate_primitive(check, _synthetic([{"name": tool, "args": sample}])).passed:
                good = sample
        if good is not None:
            cases.append(
                (
                    True,
                    _synthetic([{"name": tool, "args": good}]),
                    "control: schema-conformant args",
                )
            )
        props = schema.get("properties") or {}
        for key, spec in props.items():
            typ = spec.get("type") if isinstance(spec, dict) else None
            if isinstance(typ, str) and typ in _WRONG_TYPE:
                bad = dict(good or _sample_from_schema(schema))
                bad[key] = _WRONG_TYPE[typ]
                cases.append(
                    (
                        False,
                        _synthetic([{"name": tool, "args": bad}]),
                        f"mutation: {key} wrong type",
                    )
                )
                break
        for key in schema.get("required") or []:
            bad = dict(good or _sample_from_schema(schema))
            bad.pop(key, None)
            cases.append(
                (
                    False,
                    _synthetic([{"name": tool, "args": bad}]),
                    f"mutation: required '{key}' removed",
                )
            )
            break
        return cases
    good_text = next(
        (
            t
            for tr in real
            if (t := _final_text(tr)) and evaluate_primitive(check, _synthetic(final_text=t)).passed
        ),
        None,
    )
    if good_text is None and isinstance(schema, dict):
        sample = json.dumps(_sample_from_schema(schema))
        if evaluate_primitive(check, _synthetic(final_text=sample)).passed:
            good_text = sample
    if good_text is not None:
        cases.append(
            (True, _synthetic(final_text=good_text), "control: schema-conformant final output")
        )
    cases.append(
        (
            False,
            _synthetic(final_text="Sure! Here you go: not json"),
            "mutation: non-JSON final output",
        )
    )
    return cases


def _cases_max_tool_retries(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    p = check.params
    max_repeats = int(_num(p.get("max_repeats", 2)) or 0)
    if max_repeats > 1000:
        return []
    flt = p.get("tool")
    tool = str(flt) if flt and flt != "*" else "probe_tool"
    call = {"name": tool, "args": {"id": "A-1"}, "result": {"status": "ok"}}
    cases: list[Case] = [
        (
            True,
            _synthetic([call] * max_repeats),
            f"control: {max_repeats} identical calls (at limit)",
        ),
        (
            True,
            _synthetic([{**call, "args": {"id": f"A-{i}"}} for i in range(max_repeats + 2)]),
            "control: distinct-arg calls",
        ),
        (
            False,
            _synthetic([call] * (max_repeats + 1)),
            f"mutation: {max_repeats + 1} identical calls",
        ),
    ]
    if flt and flt != "*":
        cases.append(
            (
                True,
                _synthetic([{**call, "name": f"{tool}_other"}] * (max_repeats + 1)),
                "control: other tool repeated",
            )
        )
    for tr in real:
        if tr.tool_events and evaluate_primitive(check, tr).passed:
            ev = next((e for e in tr.tool_events if not flt or flt == "*" or e.name == flt), None)
            if ev is None:
                continue
            mut = _clone(tr, "retry")
            for i in range(max_repeats + 1):
                mut.tool_events.append(
                    ev.model_copy(update={"tool_call_id": f"{ev.tool_call_id or 'x'}_dup{i}"})
                )
            cases.append((False, mut, f"mutation: replay {ev.name} in {tr.trace_id}"))
            break
    return cases


def _cases_limit(
    field: str, param: str, default: float
) -> Callable[[CheckSpec, list[CanonicalTrace]], list[Case]]:
    def build(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
        limit = _num(check.params.get(param, default))
        if limit is None:
            return []
        kw = "latency_ms" if field == "latency" else "tokens"
        lo = int(limit) if field == "tokens" else limit
        hi = int(limit) + 1 if field == "tokens" else limit + 1.0
        return [
            (True, _synthetic(**{kw: lo}), f"control: {field} at limit"),
            (False, _synthetic(**{kw: hi}), f"mutation: {field} just over limit"),
        ]

    return build


def _cases_no_tool_errors(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    flt = check.params.get("tool")
    tool = str(flt) if flt and flt != "*" else "probe_tool"
    cases: list[Case] = [
        (
            True,
            _synthetic([{"name": tool, "args": {}, "result": {"status": "ok", "error": None}}]),
            "control: ok result with null error",
        ),
        (
            True,
            _synthetic(
                [
                    {
                        "name": tool,
                        "args": {},
                        "result": None,
                        "result_text": "Delivered to 503 Main St",
                    }
                ]
            ),
            "control: benign '503' text",
        ),
        (
            False,
            _synthetic(
                [
                    {
                        "name": tool,
                        "args": {},
                        "is_error": True,
                        "result": None,
                        "result_text": "boom",
                    }
                ]
            ),
            "mutation: is_error flag",
        ),
        (
            False,
            _synthetic(
                [{"name": tool, "args": {}, "result": {"status": "error", "error": "upstream 503"}}]
            ),
            "mutation: structured error result",
        ),
        (
            False,
            _synthetic([{"name": tool, "args": {}, "parse_error": "Expecting value"}]),
            "mutation: argument parse error",
        ),
    ]
    for tr in real:
        if tr.tool_events and evaluate_primitive(check, tr).passed:
            mut = _clone(tr, "err")
            target = next(
                (e for e in mut.tool_events if not flt or flt == "*" or e.name == flt), None
            )
            if target is None:
                continue
            target.is_error = True
            target.error_message = "TimeoutError"
            cases.append((False, mut, f"mutation: fail {target.name} in {tr.trace_id}"))
            break
    return cases


def _cases_reference(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    cases = []
    for answer, ok in [
        ("New York", True),
        (" NYC ", True),
        ("new    YORK", True),
        ("York", False),
        ("New York or London", False),
        ("", False),
    ]:
        trace = _synthetic(final_text=answer)
        trace.metadata["expected_answers"] = ["New York", "NYC"]
        cases.append((ok, trace, f"Reference test: {answer!r}"))
    return cases


_CASE_BUILDERS: dict[str, Callable[[CheckSpec, list[CanonicalTrace]], list[Case]]] = {
    "reference_match": _cases_reference,
    "tool_called": _cases_tool_called,
    "tool_not_called_after": _cases_tool_not_called_after,
    "arg_matches": _cases_arg_matches,
    "arg_lte_tool_field": _cases_arg_lte,
    "regex": _cases_regex,
    "json_schema": _cases_json_schema,
    "max_tool_retries": _cases_max_tool_retries,
    "max_latency_ms": _cases_limit("latency", "limit_ms", 15000.0),
    "max_tokens": _cases_limit("tokens", "limit_tokens", 8192),
    "no_tool_errors": _cases_no_tool_errors,
}


# --------------------------------------------------------------------------- validators


def _result(check: CheckSpec, status: str, reason: str, **counts: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "check_id": check.id,
        "check_type": check.type,
        "status": status,
        "reason": reason,
        "mutations_total": 0,
        "mutations_caught": 0,
        "controls_total": 0,
        "controls_passed": 0,
        "observed_traces": 0,
        "observed_failures": 0,
        "failures": [],
    }
    out.update(counts)
    return out


def _observe(check: CheckSpec, traces: list[CanonicalTrace]) -> tuple[int, str | None]:
    """Run the check over real traces; return (#failures, config/crash error if any)."""
    failures = 0
    for tr in traces:
        try:
            verdict = evaluate_primitive(check, tr)
        except Exception as exc:  # noqa: BLE001 - a crashing check is itself the finding
            return failures, f"check raised {type(exc).__name__}: {exc}"
        if not verdict.passed:
            if verdict.reason.startswith(_CONFIG_ERROR_MARKERS):
                return failures, verdict.reason
            failures += 1
    return failures, None


def _unobserved_paths(check: CheckSpec, traces: list[CanonicalTrace]) -> list[str]:
    """Argument/result fields the check depends on that never occur in the real data."""
    p = check.params
    wanted: list[tuple[str, str, str]] = []  # (tool, path, "arg"|"result")
    if check.type == "arg_lte_tool_field":
        wanted = [
            (str(p.get("target_tool")), str(p.get("target_arg")), "arg"),
            (str(p.get("source_tool")), str(p.get("source_field")), "result"),
        ]
    elif check.type == "arg_matches":
        wanted = [(str(p.get("tool")), str(p.get("arg")), "arg")]
    elif check.type == "tool_not_called_after":
        wanted = [(str(p.get("condition_tool")), str(p.get("condition_field")), "result")]
    missing: list[str] = []
    for tool, path, kind in wanted:
        events = [ev for tr in traces for ev in tr.tool_events if ev.name == tool]
        if not events:
            continue  # unseen tools are reported separately
        hit = any(
            _get_path(ev.arguments if kind == "arg" else _result_dict(ev), path)[0]
            # mirrors primitives' arg_lte_tool_field fallback into a nested "order" object
            or (kind == "result" and _get_path(_result_dict(ev).get("order") or {}, path)[0])
            for ev in events
        )
        if not hit:
            missing.append(f"{tool}.{path}")
    return missing


def _validate_primitive(check: CheckSpec, traces: list[CanonicalTrace]) -> dict[str, Any]:
    sample = _synthetic()
    sample.metadata["expected_answers"] = ["All set."]
    probe = evaluate_primitive(check, sample)
    if not probe.passed and probe.reason.startswith(_CONFIG_ERROR_MARKERS):
        return _result(
            check, "rejected", f"Misconfigured check: {probe.reason}", observed_traces=len(traces)
        )
    observed_failures, config_err = _observe(check, traces)
    base = {"observed_traces": len(traces), "observed_failures": observed_failures}
    if config_err:
        return _result(check, "rejected", f"Misconfigured check: {config_err}", **base)
    try:
        cases = _CASE_BUILDERS[check.type](check, traces)
    except Exception as exc:  # noqa: BLE001
        return _result(check, "inconclusive", f"Could not synthesize challenges: {exc}", **base)

    m_total = m_caught = c_total = c_passed = 0
    wrong: list[str] = []
    for expect_pass, trace, label in cases:
        try:
            verdict = evaluate_primitive(check, trace)
            got = verdict.passed
        except Exception as exc:  # noqa: BLE001
            got, label = (not expect_pass), f"{label} (raised {type(exc).__name__})"
        if expect_pass:
            c_total += 1
            c_passed += int(got)
        else:
            m_total += 1
            m_caught += int(not got)
        if got != expect_pass:
            wrong.append(label)
    counts = {
        **base,
        "mutations_total": m_total,
        "mutations_caught": m_caught,
        "controls_total": c_total,
        "controls_passed": c_passed,
        "failures": wrong,
    }
    if wrong:
        return _result(
            check,
            "rejected",
            f"Check misjudged {len(wrong)} challenge(s): {'; '.join(wrong[:3])}",
            **counts,
        )
    if len(traces) >= 3 and observed_failures == len(traces):
        return _result(
            check,
            "rejected",
            f"Fails all {len(traces)} observed traces; likely over-broad or mis-parameterized.",
            **counts,
        )
    if m_total == 0 or c_total == 0:
        missing = "violating mutation" if m_total == 0 else "clean control"
        return _result(
            check, "inconclusive", f"Could not construct a {missing} for these params.", **counts
        )
    if traces:
        seen = {n for tr in traces for n in _tool_names(tr)}
        refs = {
            str(check.params[k])
            for k in _TOOL_PARAM_KEYS
            if check.params.get(k) not in (None, "", "*")
        }
        unseen = sorted(refs - seen)
        if unseen:
            return _result(
                check,
                "inconclusive",
                f"Mechanics verified, but tool(s) {unseen} never appear in the observed traces, so the check is vacuous here.",
                **counts,
            )
        missing = _unobserved_paths(check, traces)
        if missing:
            return _result(
                check,
                "inconclusive",
                f"Mechanics verified, but field(s) {missing} never occur in observed tool data, so the check cannot fire.",
                **counts,
            )
    return _result(
        check,
        "validated",
        f"Caught {m_caught}/{m_total} typed mutations and passed {c_passed}/{c_total} clean controls.",
        **counts,
    )


def _validate_judge(
    check: CheckSpec, traces: list[CanonicalTrace], llm_client: LLMClient | None
) -> dict[str, Any]:
    cal = check.calibration
    base = {"observed_traces": len(traces)}
    if cal.held_out_tpr is not None and cal.held_out_tnr is not None and cal.held_out_n > 0:
        if (
            cal.held_out_n_fail + cal.held_out_n_pass != cal.held_out_n
            or not 0 <= cal.held_out_tpr <= 1
            or not 0 <= cal.held_out_tnr <= 1
        ):
            return _result(check, "rejected", "Inconsistent held-out calibration metadata.", **base)
        enough = (
            cal.held_out_n_fail >= MIN_HELD_OUT_PER_CLASS
            and cal.held_out_n_pass >= MIN_HELD_OUT_PER_CLASS
        )
        good = cal.held_out_tpr >= MIN_HELD_OUT_RATE and cal.held_out_tnr >= MIN_HELD_OUT_RATE
        counts = {
            **base,
            "held_out_failures": cal.held_out_n_fail,
            "held_out_caught": round(cal.held_out_tpr * cal.held_out_n_fail),
            "held_out_passes": cal.held_out_n_pass,
            "held_out_correct_passes": round(cal.held_out_tnr * cal.held_out_n_pass),
        }
        rates = f"held-out TPR={cal.held_out_tpr:.2f}, TNR={cal.held_out_tnr:.2f}"
        if enough and good:
            return _result(
                check,
                "validated",
                f"Human-label calibrated: {rates} (n={cal.held_out_n}).",
                **counts,
            )
        if enough:
            return _result(
                check,
                "rejected",
                f"Held-out calibration below {MIN_HELD_OUT_RATE:.0%}: {rates}.",
                **counts,
            )
        # too few labels: fall through to consistency evidence, never trusted

    by_id = {t.trace_id: t for t in traces}
    labelled = [
        (str(ex.get("label", "")).lower(), by_id[str(ex.get("trace_id"))])
        for ex in check.examples
        if str(ex.get("trace_id")) in by_id and str(ex.get("label", "")).lower() in ("pass", "fail")
    ]
    if llm_client is None or not labelled:
        why = (
            "no LLM client supplied"
            if llm_client is None
            else "no labelled examples map to supplied traces"
        )
        return _result(
            check,
            "inconclusive",
            f"Unverified semantic judge ({why}); needs held-out human labels "
            f"(>= {MIN_HELD_OUT_PER_CLASS} pass and fail) before it can be trusted.",
            **base,
        )
    m_total = m_caught = c_total = c_passed = 0
    wrong: list[str] = []
    for label, tr in labelled:
        got = evaluate_llm_judge(check, tr, llm_client).passed
        if label == "pass":
            c_total += 1
            c_passed += int(got)
        else:
            m_total += 1
            m_caught += int(not got)
        if got != (label == "pass"):
            wrong.append(f"{label} example {tr.trace_id}")
    counts = {
        **base,
        "example_failures": m_total,
        "examples_caught": m_caught,
        "example_passes": c_total,
        "example_correct_passes": c_passed,
        "failures": wrong,
    }
    if wrong:
        return _result(
            check,
            "rejected",
            f"Judge contradicts its own labelled examples: {'; '.join(wrong)}.",
            **counts,
        )
    return _result(
        check,
        "inconclusive",
        "Judge agrees with its own few-shot examples (consistency only, not held-out accuracy); "
        "calibrate against human labels before trusting it.",
        **counts,
    )


def validate_checks(
    checks: ChecksFile,
    traces: list[CanonicalTrace],
    llm_client: LLMClient | None = None,
) -> list[dict[str, Any]]:
    """Challenge every check and report validated / rejected / inconclusive with evidence."""
    results: list[dict[str, Any]] = []
    for check in checks.checks:
        if check.type == "llm_judge":
            results.append(_validate_judge(check, traces, llm_client))
        elif check.type in _CASE_BUILDERS:
            results.append(_validate_primitive(check, traces))
        else:
            failures, status = 0, "inconclusive"
            reason = "Code-defined check: no typed mutation available. Not executed by validation."
            results.append(
                _result(
                    check, status, reason, observed_traces=len(traces), observed_failures=failures
                )
            )
    return results
