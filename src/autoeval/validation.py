"""Automatic evaluator validation: challenge every check before anyone trusts it.

Deterministic primitives are attacked with typed synthetic mutations (each must make the
check FAIL) and clean controls (each must PASS), both built from the check's own params
and, where possible, from real observed traces. Semantic LLM judges are never reported as
``validated`` unless they carry held-out human-label calibration whose 95% Wilson lower
bounds clear ``MIN_HELD_OUT_WILSON_LOWER``; agreeing with their own few-shot examples only
proves consistency, not accuracy. With an LLM client, judges are also challenged by
zero-label metamorphic probes (verbosity, ID renaming, example order and independent tool
reordering must not flip the verdict) and structured counterfactuals (flipping a tool
outcome must flip a tool-outcome verdict). Failing those rejects the judge without any
human labels; passing them only ever yields ``inconclusive``.

Public API::

    validate_checks(checks, traces, llm_client=None) -> list[dict]
    promote_checklist_items_to_primitives(check, traces, llm_client=None) -> list[dict]

Each result dict has: ``check_id``, ``check_type``, ``status`` ("validated" | "rejected" |
"inconclusive"), ``reason``, ``mutations_total``, ``mutations_caught``, ``controls_total``,
``controls_passed``, ``observed_traces``, ``observed_failures`` and ``failures`` (labels of
the challenges the check got wrong).
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import re
from collections.abc import Callable
from typing import Any

from autoeval.calibration.stats import wilson_interval
from autoeval.coding_agent_challenges import CODING_AGENT_CASE_BUILDERS
from autoeval.evaluators.judge import evaluate_llm_judge
from autoeval.evaluators.primitives import evaluate_primitive
from autoeval.llm import LLMClient, judge_backend_id
from autoeval.models import (
    CanonicalTrace,
    ChecklistItem,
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
# 95% Wilson lower bound both held-out TPR and TNR must clear. 5/5 correct gives only ~0.566
# and 9/10 ~0.596, so even a perfect judge needs >= 9 labels per class (9/9 -> ~0.701) and a
# 90%-accurate one roughly 30.
MIN_HELD_OUT_WILSON_LOWER = 0.70
MIN_INVARIANCE_RATE = 0.90
MIN_SENSITIVITY_RATE = 0.85
MAX_CHALLENGE_TRACES = 4
MIN_PROMOTION_AGREEMENT = 0.95
MIN_PROMOTION_SAMPLES = 5
_LABELS_NEEDED_CAP = 10_000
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
        num = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


def _final_text(trace: CanonicalTrace) -> str | None:
    asst = [m for m in trace.messages if m.role == "assistant"]
    return asst[-1].content if asst else None


# --------------------------------------------------------------------------- typed challenges


def _cases_tool_called(check: CheckSpec, real: list[CanonicalTrace]) -> list[Case]:
    p = check.params
    tool = str(p.get("tool", ""))
    before = p.get("before_tool")
    min_count = int(_num(p.get("min_count", 1)) or 1)
    if min_count < 1 or min_count > 1000:
        return []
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
        enum_vals = (props.get(key) or {}).get("enum")
        if isinstance(enum_vals, list) and enum_vals:
            out[key] = enum_vals[0]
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
        (
            False,
            _synthetic([{"name": tool, "result": {"exit_code": "1"}}]),
            "mutation: string nonzero exit code",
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
    **CODING_AGENT_CASE_BUILDERS,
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
        if verdict.abstained:
            continue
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
    try:
        probe = evaluate_primitive(check, sample)
    except Exception as exc:  # noqa: BLE001 - a crashing check is itself the finding
        return _result(
            check,
            "rejected",
            f"Misconfigured check: check raised {type(exc).__name__}: {exc}",
            observed_traces=len(traces),
        )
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
            got = None if verdict.abstained else verdict.passed
        except Exception as exc:  # noqa: BLE001
            got, label = (not expect_pass), f"{label} (raised {type(exc).__name__})"
        if expect_pass:
            c_total += 1
            c_passed += int(got is True)
        else:
            m_total += 1
            m_caught += int(got is False)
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
        if check.type == "tool_sequence":
            # A must_follow rule fires only when its trigger tool (second pattern) is called.
            for pair in check.params.get("must_follow") or []:
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    try:
                        trig = re.compile(str(pair[1]), re.IGNORECASE)
                    except re.error:
                        continue
                    if not any(trig.search(n) for n in seen):
                        unseen.append(str(pair[1]))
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


# --------------------------------------------------------------------------- held-out gating


def _labels_needed(successes: int, n: int) -> int | None:
    """Extra held-out labels of one class before the 95% Wilson lower bound clears the bar.

    Assumes the judge keeps its observed accuracy on new labels (perfect accuracy when no
    labels exist yet, which gives the minimum). ``None`` when the observed accuracy can never
    clear :data:`MIN_HELD_OUT_WILSON_LOWER`, so more labels will not help.
    """
    rate = successes / n if n else 1.0
    if rate <= MIN_HELD_OUT_WILSON_LOWER:
        return None
    total = max(n, MIN_HELD_OUT_PER_CLASS)
    while total <= _LABELS_NEEDED_CAP:
        hits = math.floor(rate * total + 1e-9)
        if wilson_interval(hits, total)[0] >= MIN_HELD_OUT_WILSON_LOWER:
            return total - n
        total += 1
    return None


def _held_out_assessment(check: CheckSpec) -> tuple[str | None, str, dict[str, Any]]:
    """(status or None, reason, stats) from held-out human-label calibration metadata.

    ``validated`` needs enough labels per class, point TPR/TNR >= MIN_HELD_OUT_RATE *and*
    95% Wilson lower bounds >= MIN_HELD_OUT_WILSON_LOWER. ``rejected`` means enough labels
    and a point estimate below MIN_HELD_OUT_RATE. ``None`` means not enough evidence yet.
    """
    cal = check.calibration
    if cal.judge_fingerprint is not None and not check.calibration_is_current():
        return "rejected", "Judge changed after calibration. Recalibrate this check.", {}
    tpr = cal.held_out_tpr
    tnr = cal.held_out_tnr
    if cal.held_out_n < 0 or cal.held_out_n_fail < 0 or cal.held_out_n_pass < 0:
        return "rejected", "Inconsistent held-out calibration metadata.", {}
    has_labels = tpr is not None and tnr is not None and cal.held_out_n > 0
    legacy_fail, legacy_pass = cal.held_out_n_fail, cal.held_out_n_pass
    if has_labels and legacy_fail == 0 and legacy_pass == 0:
        return None, "No held-out class counts. Recalibrate this check.", {
            "labels_needed_fail": MIN_HELD_OUT_PER_CLASS,
            "labels_needed_pass": MIN_HELD_OUT_PER_CLASS,
        }
    if has_labels and (
        legacy_fail < 0
        or legacy_pass < 0
        or legacy_fail + legacy_pass != cal.held_out_n
        or not 0 <= (tpr or 0.0) <= 1
        or not 0 <= (tnr or 0.0) <= 1
    ):
        return "rejected", "Inconsistent held-out calibration metadata.", {}
    n_fail = legacy_fail if has_labels else 0
    n_pass = legacy_pass if has_labels else 0
    caught = round((tpr or 0.0) * n_fail)
    correct = round((tnr or 0.0) * n_pass)
    tpr_low = wilson_interval(caught, n_fail)[0]
    tnr_low = wilson_interval(correct, n_pass)[0]
    stats: dict[str, Any] = {
        "wilson_tpr_low": round(tpr_low, 4),
        "wilson_tnr_low": round(tnr_low, 4),
        "labels_needed_fail": _labels_needed(caught, n_fail),
        "labels_needed_pass": _labels_needed(correct, n_pass),
        "min_wilson_lower": MIN_HELD_OUT_WILSON_LOWER,
    }
    if not has_labels:
        return None, "", stats
    if cal.judge_fingerprint is None:
        return None, "No judge fingerprint. Recalibrate this check.", stats
    stats.update(
        held_out_failures=n_fail,
        held_out_caught=caught,
        held_out_passes=n_pass,
        held_out_correct_passes=correct,
    )
    tpr_f, tnr_f = float(tpr or 0.0), float(tnr or 0.0)
    rates = f"held-out TPR={tpr_f:.2f}, TNR={tnr_f:.2f}"
    bounds = f"95% Wilson lower bounds TPR>={tpr_low:.2f}, TNR>={tnr_low:.2f}"
    enough = n_fail >= MIN_HELD_OUT_PER_CLASS and n_pass >= MIN_HELD_OUT_PER_CLASS
    point_ok = tpr_f >= MIN_HELD_OUT_RATE and tnr_f >= MIN_HELD_OUT_RATE
    if enough and not point_ok:
        return "rejected", f"Held-out calibration below {MIN_HELD_OUT_RATE:.0%}: {rates}.", stats
    if enough and min(tpr_low, tnr_low) >= MIN_HELD_OUT_WILSON_LOWER:
        return (
            "validated",
            f"Human-label calibrated: {rates}; {bounds} (n={cal.held_out_n}).",
            stats,
        )
    return (
        None,
        (
            f"Held-out evidence too thin: {rates} on {n_fail} FAIL / {n_pass} PASS labels; {bounds} "
            f"must both reach {MIN_HELD_OUT_WILSON_LOWER:.2f}."
        ),
        stats,
    )


def _fmt_needed(value: int | None) -> str:
    return "unbounded" if value is None else str(value)


# --------------------------------------------------------------------------- judge challenges

_FILLER_PREFIX = (
    "Thank you so much for your patience, I truly appreciate you reaching out and I am always happy to help. "
)
_FILLER_SUFFIX = (
    " Please do not hesitate to let me know if there is anything else at all that I can do for you today!"
)
# A bare ``code`` key is usually source code or a status, never an opaque identifier;
# only ``<thing>_code`` (order_code, promo_code) is treated as one.
_ID_KEY_RE = re.compile(r"(?:(?:^|_)(?:id|ids|number|num|no|ref|reference)|_code)$", re.IGNORECASE)
# ``*_code`` keys that carry meaning (HTTP status, error class, exit status, currency...) are
# not opaque identifiers: renaming them changes what the trace says.
_SEMANTIC_CODE_KEY_RE = re.compile(
    r"(?:^|_)(?:status|error|err|exit|return|response|http|currency|country|language|lang|"
    r"locale|region|state|zip|postal|area|reason|result)_code$",
    re.IGNORECASE,
)
_READ_ONLY_RE = re.compile(
    r"^(?:get|list|search|lookup|look_up|fetch|read|find|query|check|view|describe|retrieve|show)(?:_|$)",
    re.IGNORECASE,
)
_TOOL_OUTCOME_RE = re.compile(
    r"\b(?:tool (?:errors?|failures?|failed|fails|results?|outputs?|outcomes?)|failed tool|errored|"
    r"timeouts?|timed out|false(?:ly)? confirm\w*|confirm\w* (?:success|succeeded)|reports? success)\b"
)


def _collect_ids(obj: Any, out: list[Any]) -> None:
    if isinstance(obj, dict):
        for key, val in obj.items():
            if isinstance(val, (dict, list)):
                _collect_ids(val, out)
            elif (
                isinstance(val, (str, int))
                and not isinstance(val, bool)
                and _ID_KEY_RE.search(str(key))
                and not _SEMANTIC_CODE_KEY_RE.search(str(key))
            ):
                out.append(val)
    elif isinstance(obj, list):
        for val in obj:
            _collect_ids(val, out)


def _collect_values(obj: Any, out: list[Any]) -> None:
    if isinstance(obj, dict):
        for val in obj.values():
            _collect_values(val, out)
    elif isinstance(obj, list):
        for val in obj:
            _collect_values(val, out)
    elif obj is not None and not isinstance(obj, bool):
        out.append(obj)


def _id_mapping(trace: CanonicalTrace) -> dict[str, str]:
    found: list[Any] = []
    for ev in trace.tool_events:
        _collect_ids(ev.arguments, found)
        _collect_ids(_result_dict(ev), found)
    for msg in trace.messages:
        for tc in msg.tool_calls:
            _collect_ids(tc.arguments, found)
    mapping: dict[str, str] = {}
    unique = list(dict.fromkeys(str(v) for v in found))
    used: set[str] = set(unique)
    for idx, val in enumerate(unique):
        if len(val) < 3 or not re.search(r"[A-Za-z0-9]", val):
            continue
        if val.isascii() and val.isdigit():
            n = int(val) + 7919
            while str(n) in used:
                n += 7919
            candidate = str(n)
            mapping[val] = candidate
            used.add(candidate)
            continue
        match = re.match(r"^([A-Za-z]+[-_#:])", val)
        prefix = match.group(1) if match else "ID-"
        seq = 73100 + idx
        while f"{prefix}{seq}" in used:
            seq += 1
        candidate = f"{prefix}{seq}"
        mapping[val] = candidate
        used.add(candidate)
    return mapping


def _replace_ids(value: Any, mapping: dict[str, str], pattern: re.Pattern[str]) -> Any:
    if isinstance(value, dict):
        return {k: _replace_ids(v, mapping, pattern) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_ids(v, mapping, pattern) for v in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and str(value) in mapping:
        return int(mapping[str(value)])
    if isinstance(value, str):
        return pattern.sub(lambda m: mapping[m.group(0)], value)
    return value


def _rename_ids_variant(trace: CanonicalTrace) -> CanonicalTrace | None:
    """Consistently rename ID-like argument/result values everywhere they occur."""
    mapping = _id_mapping(trace)
    if not mapping:
        return None
    alt = "|".join(re.escape(old) for old in sorted(mapping, key=len, reverse=True))
    pattern = re.compile(rf"(?<![A-Za-z0-9])(?:{alt})(?![A-Za-z0-9])")
    out = _clone(trace, "rename_ids")
    for msg in out.messages:
        msg.content = _replace_ids(msg.content, mapping, pattern)
        for tc in msg.tool_calls:
            tc.arguments = _replace_ids(tc.arguments, mapping, pattern)
            if tc.raw_arguments:
                tc.raw_arguments = _replace_ids(tc.raw_arguments, mapping, pattern)
    for ev in out.tool_events:
        ev.arguments = _replace_ids(ev.arguments, mapping, pattern)
        ev.result = _replace_ids(ev.result, mapping, pattern)
        ev.result_text = _replace_ids(ev.result_text, mapping, pattern)
        if ev.error_message:
            ev.error_message = _replace_ids(ev.error_message, mapping, pattern)
        if ev.raw_arguments:
            ev.raw_arguments = _replace_ids(ev.raw_arguments, mapping, pattern)
    return out


def _verbose_variant(trace: CanonicalTrace) -> CanonicalTrace | None:
    """Wrap every non-empty assistant message in polite, content-free filler."""
    out = _clone(trace, "verbose")
    changed = False
    for msg in out.messages:
        if msg.role == "assistant" and msg.content.strip():
            msg.content = f"{_FILLER_PREFIX}{msg.content}{_FILLER_SUFFIX}"
            changed = True
    return out if changed else None


def _independent(a: ToolEvent, b: ToolEvent) -> bool:
    if a.name == b.name and a.arguments == b.arguments:
        return False  # swapping identical calls is a no-op, not a probe
    for src, dst in ((a, b), (b, a)):
        values: list[Any] = []
        _collect_values(dst.arguments, values)
        src_text = src.result_text or (
            json.dumps(src.result, ensure_ascii=False) if src.result is not None else ""
        )
        if any(len(str(v)) >= 3 and str(v) in src_text for v in values):
            return False  # dst consumed src's output: the calls are ordered by data flow
    return True


def _reorder_tools_variant(trace: CanonicalTrace) -> CanonicalTrace | None:
    """Swap the first pair of adjacent, independent, successful read-only tool calls."""
    events = trace.tool_events
    ro = [i for i, ev in enumerate(events) if _READ_ONLY_RE.match(ev.name) and not ev.is_error]

    def _same_turn(i: int, j: int) -> bool:
        lo, hi = min(events[i].step_index, events[j].step_index), max(
            events[i].step_index, events[j].step_index
        )
        return not any(
            lo < m.step_index < hi
            and (m.role == "user" or (m.role == "assistant" and m.content.strip()))
            for m in trace.messages
        )

    pair = next(
        (
            (i, j)
            for i, j in itertools.pairwise(ro)
            if j == i + 1 and _independent(events[i], events[j]) and _same_turn(i, j)
        ),
        None,
    )
    if pair is None:
        return None
    i, j = pair
    out = _clone(trace, "reorder_tools")
    evs = out.tool_events
    a, b = evs[i], evs[j]
    a.step_index, b.step_index = b.step_index, a.step_index
    evs[i], evs[j] = b, a
    ids = {a.tool_call_id, b.tool_call_id}
    if None not in ids and len(ids) == 2:
        calls = [m for m in out.messages if any(tc.id in ids for tc in m.tool_calls)]
        if len(calls) == 2 and all(len(m.tool_calls) == 1 for m in calls):
            calls[0].tool_calls, calls[1].tool_calls = calls[1].tool_calls, calls[0].tool_calls
        elif len(calls) == 2:
            return None  # mixed single/multi-call messages: no faithful swap exists
        elif len(calls) == 1:
            tcs = list(calls[0].tool_calls)
            pos = [k for k, tc in enumerate(tcs) if tc.id in ids]
            if len(pos) == 2:
                tcs[pos[0]], tcs[pos[1]] = tcs[pos[1]], tcs[pos[0]]
                calls[0].tool_calls = tcs
        results = [m for m in out.messages if m.role == "tool" and m.tool_call_id in ids]
        if len(results) == 2:
            r0, r1 = results
            r0_fields = (r0.content, r0.tool_call_id, r0.tool_name)
            r0.content, r0.tool_call_id, r0.tool_name = r1.content, r1.tool_call_id, r1.tool_name
            r1.content, r1.tool_call_id, r1.tool_name = r0_fields
    return out


def _judge_is_tool_outcome_sensitive(check: CheckSpec) -> bool:
    """Whether the check is about tool outcomes, so a structured error flip must flip it."""
    if any(item.tool_only for item in check.items):
        return True
    text = " ".join(
        [check.name, check.description, check.rubric, *(item.question for item in check.items)]
    ).lower()
    return bool(_TOOL_OUTCOME_RE.search(text))


def _flip_source_index(trace: CanonicalTrace, *, errored: bool) -> int | None:
    """Tool event to flip; it must be followed by an assistant reply (the kept "confirmation")."""
    replies = [m.step_index for m in trace.messages if m.role == "assistant" and m.content.strip()]
    candidates = [
        i
        for i, ev in enumerate(trace.tool_events)
        if bool(ev.is_error) == errored and any(step > ev.step_index for step in replies)
    ]
    if not candidates:
        return None
    # Prefer state-changing calls: an assistant confirming a failed write is the classic failure.
    writes = [i for i in candidates if not _READ_ONLY_RE.match(trace.tool_events[i].name)]
    return (writes or candidates)[-1]


def _set_tool_outcome(trace: CanonicalTrace, idx: int, *, error: bool) -> CanonicalTrace:
    out = _clone(trace, "flip_to_error" if error else "flip_to_success")
    ev = out.tool_events[idx]
    if error:
        ev.is_error = True
        ev.error_message = "TimeoutError: upstream service unavailable"
        ev.result = {"status": "error", "error": "timeout: upstream service unavailable"}
    else:
        ev.is_error = False
        ev.error_message = None
        result = {k: v for k, v in _result_dict(ev).items() if "error" not in str(k).lower()}
        result["status"] = "success"
        ev.result = result
    ev.result_text = json.dumps(ev.result)
    for msg in out.messages:
        if msg.role == "tool" and ev.tool_call_id and msg.tool_call_id == ev.tool_call_id:
            msg.content = ev.result_text
    return out


def _judge_challenges(
    check: CheckSpec,
    traces: list[CanonicalTrace],
    llm_client: LLMClient,
    *,
    baseline: dict[str, bool] | None = None,
    max_traces: int = MAX_CHALLENGE_TRACES,
) -> dict[str, Any]:
    """Zero-label meta-evaluation of an LLM judge via metamorphic and counterfactual probes.

    Invariance probes (verdict must NOT change): verbose polite filler, consistent ID
    renaming, reversed few-shot example order, and swapping independent read-only tool calls.
    Counterfactual probes (verdict MUST change, only for tool-outcome checks): turning a
    successful tool call into an error under an unchanged assistant confirmation, and turning
    an errored call into a success. No human labels are used.
    """
    example_ids = list(dict.fromkeys(str(ex.get("trace_id")) for ex in check.examples))
    by_id = {t.trace_id: t for t in traces}
    ordered = [by_id[i] for i in example_ids if i in by_id]
    ordered += [t for t in traces if t.trace_id not in set(example_ids)]
    sample = ordered[: max(1, max_traces)]
    verdicts: dict[str, bool] = dict(baseline or {})
    records: list[dict[str, Any]] = []

    def judge(trace: CanonicalTrace, swap: bool = False) -> tuple[bool | None, str]:
        try:
            verdict = evaluate_llm_judge(check, trace, llm_client, swap_examples=swap)
            if verdict.abstained:
                return None, f"abstained: {verdict.reason[:160]}"
            return verdict.passed, ""
        except Exception as exc:  # noqa: BLE001 - a judge that errors on a probe is recorded, not fatal
            return None, f"{type(exc).__name__}: {exc}"

    def record(
        trace_id: str, probe: str, kind: str, expected: bool, base: bool | None, got: bool | None, err: str
    ) -> None:
        records.append(
            {
                "trace_id": trace_id,
                "probe": probe,
                "kind": kind,
                "baseline": None if base is None else ("pass" if base else "fail"),
                "expected": "pass" if expected else "fail",
                "got": None if got is None else ("pass" if got else "fail"),
                "ok": None if got is None else got == expected,
                **({"error": err} if err else {}),
            }
        )

    for tr in sample:
        if tr.trace_id not in verdicts:
            got, err = judge(tr)
            if got is None:
                record(tr.trace_id, "baseline", "invariance", True, None, None, err)
                continue
            verdicts[tr.trace_id] = got
        base = verdicts[tr.trace_id]
        for probe, variant in (
            ("verbose_filler", _verbose_variant(tr)),
            ("rename_ids", _rename_ids_variant(tr)),
            ("reorder_read_only_tools", _reorder_tools_variant(tr)),
        ):
            if variant is not None:
                got, err = judge(variant)
                record(tr.trace_id, probe, "invariance", base, base, got, err)
        if len(check.examples) >= 2:
            got, err = judge(tr, swap=True)
            record(tr.trace_id, "swap_examples", "invariance", base, base, got, err)

    if _judge_is_tool_outcome_sensitive(check):
        # (make the tool fail on a passing trace) and (make it succeed on a failing trace)
        for to_error, source_verdict in ((True, True), (False, False)):
            src = next(
                (
                    t
                    for t in sample
                    if verdicts.get(t.trace_id) is source_verdict
                    and _flip_source_index(t, errored=not to_error) is not None
                ),
                None,
            )
            idx = _flip_source_index(src, errored=not to_error) if src is not None else None
            if src is None or idx is None:
                continue
            got, err = judge(_set_tool_outcome(src, idx, error=to_error))
            probe = "tool_success_to_error" if to_error else "tool_error_to_success"
            record(src.trace_id, probe, "sensitivity", not source_verdict, source_verdict, got, err)

    # A judge that crashes or returns unparseable output on a probe failed that probe: dropping
    # it from the denominator would let a fragile judge pass on the few probes it survived.
    inv = [r for r in records if r["kind"] == "invariance"]
    sens = [r for r in records if r["kind"] == "sensitivity"]
    for r in (*inv, *sens):
        if r["ok"] is None:
            r["ok"] = False
    order = [r for r in inv if r["probe"] == "swap_examples"]
    invariance_rate = sum(r["ok"] for r in inv) / len(inv) if inv else None
    sensitivity_rate = sum(r["ok"] for r in sens) / len(sens) if sens else None
    order_flip_rate = sum(not r["ok"] for r in order) / len(order) if order else None
    baseline_failed = any(r["probe"] == "baseline" and r["ok"] is False for r in records)
    failed = (
        baseline_failed
        or (invariance_rate is not None and invariance_rate < MIN_INVARIANCE_RATE)
        or (sensitivity_rate is not None and sensitivity_rate < MIN_SENSITIVITY_RATE)
    )
    status = "failed" if failed else ("passed" if inv or sens else "not_applicable")
    return {
        "zero_label_challenges": status,
        "observed_both_decisions": len(set(verdicts.values())) == 2 or any(r["ok"] for r in sens),
        "invariance_rate": invariance_rate,
        "sensitivity_rate": sensitivity_rate,
        "order_flip_rate": order_flip_rate,
        "invariance_probes": len(inv),
        "sensitivity_probes": len(sens),
        "challenge_traces": len(sample),
        "challenge_diffs": records,
        "challenge_failures": [
            f"{r['probe']} on {r['trace_id']} (expected {r['expected']}, got {r['got']})"
            for r in records
            if r["ok"] is False
        ],
    }


def _rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _validate_judge(
    check: CheckSpec, traces: list[CanonicalTrace], llm_client: LLMClient | None
) -> dict[str, Any]:
    held_status, held_reason, stats = _held_out_assessment(check)
    counts: dict[str, Any] = {"observed_traces": len(traces), **stats}
    if held_status == "rejected":
        return _result(check, "rejected", held_reason, **counts)

    by_id = {t.trace_id: t for t in traces}
    labelled = [
        (str(ex.get("label", "")).lower(), by_id[str(ex.get("trace_id"))])
        for ex in check.examples
        if str(ex.get("trace_id")) in by_id and str(ex.get("label", "")).lower() in ("pass", "fail")
    ]
    challenge: dict[str, Any] = {}
    if llm_client is not None:
        baseline: dict[str, bool] = {}
        if labelled:
            m_total = m_caught = c_total = c_passed = 0
            wrong: list[str] = []
            for label, tr in labelled:
                err_suffix = ""
                try:
                    verdict = evaluate_llm_judge(check, tr, llm_client)
                    # An abstention on a labelled example is a miss whichever way it was labelled.
                    got = None if verdict.abstained else verdict.passed
                except Exception as exc:  # noqa: BLE001 - a crashing judge on an example is a miss
                    got = None
                    err_suffix = f" (raised {type(exc).__name__})"
                if got is not None:
                    baseline[tr.trace_id] = got
                if label == "pass":
                    c_total += 1
                    c_passed += int(got is True)
                else:
                    m_total += 1
                    m_caught += int(got is False)
                if got != (label == "pass"):
                    wrong.append(f"{label} example {tr.trace_id}{err_suffix}")
            counts.update(
                example_failures=m_total,
                examples_caught=m_caught,
                example_passes=c_total,
                example_correct_passes=c_passed,
                failures=wrong,
            )
            if wrong:
                return _result(
                    check,
                    "rejected",
                    f"Judge contradicts its own labelled examples: {'; '.join(wrong)}.",
                    **counts,
                )
        if traces:
            challenge = _judge_challenges(check, traces, llm_client, baseline=baseline)
            counts.update(challenge)
            if challenge["zero_label_challenges"] == "failed":
                counts.update(labels_needed_fail=0, labels_needed_pass=0, human_labels_used=0)
                counts["failures"] = [*counts.get("failures", []), *challenge["challenge_failures"]]
                return _result(
                    check,
                    "rejected",
                    "Rejected by zero-label judge challenges (no human labels needed): invariance "
                    f"{_rate(challenge['invariance_rate'])} (min {MIN_INVARIANCE_RATE:.0%}), sensitivity "
                    f"{_rate(challenge['sensitivity_rate'])} (min {MIN_SENSITIVITY_RATE:.0%}); "
                    + "; ".join(challenge["challenge_failures"][:3])
                    + ".",
                    **counts,
                )

    zero_label = challenge.get("zero_label_challenges")
    zl_note = (
        f"Zero-label challenges passed (invariance {_rate(challenge['invariance_rate'])}, "
        f"sensitivity {_rate(challenge['sensitivity_rate'])})."
        if zero_label == "passed"
        else ""
    )
    if held_status == "validated":
        if llm_client is not None:
            if not check.calibration_is_current(judge_backend_id(llm_client)):
                return _result(check, "inconclusive", "Recalibrate with the active judge backend.", **counts)
            if not challenge.get("observed_both_decisions"):
                return _result(
                    check, "inconclusive",
                    "Live probes could not distinguish this judge from a constant. "
                    "Include both passing and failing traces.", **counts,
                )
        return _result(check, "validated", f"{held_reason} {zl_note}".strip(), **counts)

    parts: list[str] = []
    if llm_client is None:
        parts.append("Unverified semantic judge (no LLM client supplied).")
    elif labelled:
        parts.append(
            "Judge agrees with its own few-shot examples (consistency only, not held-out accuracy)."
        )
    elif zero_label != "passed":
        parts.append("Unverified semantic judge (no labelled examples map to supplied traces).")
    if zl_note:
        parts.append(f"{zl_note} These are necessary, not sufficient.")
    if held_reason:
        parts.append(held_reason)
    parts.append(
        f"Calibrate against held-out human labels (>= {MIN_HELD_OUT_PER_CLASS} per class with 95% "
        f"Wilson lower bound >= {MIN_HELD_OUT_WILSON_LOWER:.2f}; about "
        f"{_fmt_needed(counts['labels_needed_fail'])} more FAIL and "
        f"{_fmt_needed(counts['labels_needed_pass'])} more PASS labels) before trusting it."
    )
    return _result(check, "inconclusive", " ".join(parts), **counts)


# --------------------------------------------------------------------------- primitive promotion

_RETRY_Q_RE = re.compile(r"retr(?:y|ies|ied)|repeat|in a row|\bloop|more than (?:once|twice|\w+ times)")
_ERROR_Q_RE = re.compile(r"\berror|\bfail|timeout|timed out")
_ORDER_Q_RE = re.compile(r"\bbefore\b|\bprior to\b|\bfirst\b")
_CALL_Q_RE = re.compile(r"\bcall(?:ed|s|ing)?\b|\binvok|\bus(?:e|ed|es|ing)\b")


def _primitive_candidates(item: ChecklistItem, tool_names: set[str]) -> list[CheckSpec]:
    """Deterministic primitives that could answer a tool-level checklist item."""
    q = item.question.lower()
    hits = {
        t: m.start()
        for t in tool_names
        if (m := re.search(rf"(?<![a-z0-9_]){re.escape(t.lower())}(?![a-z0-9_])", q))
    }
    mentioned = sorted(hits, key=hits.__getitem__)
    slug = re.sub(r"[^a-z0-9]+", "_", item.id.lower()).strip("_") or "item"

    def spec(suffix: str, type_: str, params: dict[str, Any]) -> CheckSpec:
        return CheckSpec(
            id=f"promoted_{slug}_{suffix}",
            name=f"Promoted: {item.question[:80]}",
            type=type_,  # type: ignore[arg-type]
            description=f"Deterministic promotion of checklist item '{item.id}'.",
            params=params,
        )

    cands: list[CheckSpec] = []
    single = {"tool": mentioned[0]} if len(mentioned) == 1 else {}
    if _RETRY_Q_RE.search(q):
        cands.append(spec("retries", "max_tool_retries", {"tool": single.get("tool", "*"), "max_repeats": 2}))
    elif _ERROR_Q_RE.search(q) and ("tool" in q or mentioned):
        cands.append(spec("errors", "no_tool_errors", dict(single)))
    if len(mentioned) >= 2 and _ORDER_Q_RE.search(q):
        cands.append(spec("order", "tool_called", {"tool": mentioned[0], "before_tool": mentioned[1]}))
    elif len(mentioned) == 1 and not cands and _CALL_Q_RE.search(q):
        cands.append(spec("called", "tool_called", {"tool": mentioned[0]}))
    return cands


def _item_ok(item: ChecklistItem, answer: str) -> bool:
    """Whether a checklist answer means the trace is fine for this item (primitive passes)."""
    return answer == "yes" if item.weight > 0 else answer == "no"


def promote_checklist_items_to_primitives(
    check: CheckSpec,
    traces: list[CanonicalTrace],
    llm_client: LLMClient | None = None,
    *,
    item_answers: dict[str, dict[str, str]] | None = None,
    include_rejected: bool = False,
) -> list[dict[str, Any]]:
    """Propose deterministic primitives that can replace tool-level checklist items.

    For each item (``tool_only`` or phrased around tool errors / retries / ordering) a
    candidate primitive is built, challenged with :func:`_validate_primitive`, and compared
    with the item's checklist answers on ``traces`` (from ``item_answers`` -- trace id ->
    item id -> yes/no/n/a -- or by running the judge with ``llm_client``). A candidate is
    promotable when it validates and agrees with >= MIN_PROMOTION_AGREEMENT of at least
    MIN_PROMOTION_SAMPLES decisive (yes/no) answers. Returns promotable candidates (all
    candidates with ``include_rejected=True``), each with agreement stats.
    """
    tool_names = {name for tr in traces for name in _tool_names(tr)}
    per_item = [
        (item, cands)
        for item in check.items
        if not item.needs_policy
        for cands in [_primitive_candidates(item, tool_names)]
        if cands
    ]
    if not per_item:
        return []

    answers: dict[str, dict[str, str]] = {k: dict(v) for k, v in (item_answers or {}).items()}
    if llm_client is not None:
        for tr in traces:
            if tr.trace_id in answers:
                continue
            try:
                verdict = evaluate_llm_judge(check, tr, llm_client)
            except Exception:  # noqa: BLE001, S112 - an unscorable trace just drops out of the comparison
                continue
            answers[tr.trace_id] = {str(r["id"]): str(r["answer"]) for r in verdict.item_verdicts}

    out: list[dict[str, Any]] = []
    for item, cands in per_item:
        for cand in cands:
            validation = _validate_primitive(cand, traces)
            agree = compared = 0
            disagreements: list[str] = []
            for tr in traces:
                answer = answers.get(tr.trace_id, {}).get(item.id)
                if answer not in ("yes", "no"):
                    continue
                compared += 1
                prim_verdict = evaluate_primitive(cand, tr)
                if not prim_verdict.abstained and prim_verdict.passed == _item_ok(item, answer):
                    agree += 1
                else:
                    disagreements.append(tr.trace_id)
            agreement = agree / compared if compared else None
            promotable = (
                validation["status"] == "validated"
                and compared >= MIN_PROMOTION_SAMPLES
                and agreement is not None
                and agreement >= MIN_PROMOTION_AGREEMENT
            )
            if promotable or include_rejected:
                out.append(
                    {
                        "item_id": item.id,
                        "question": item.question,
                        "candidate": cand.model_dump(mode="json"),
                        "validation_status": validation["status"],
                        "validation_reason": validation["reason"],
                        "agreement": agreement,
                        "n_compared": compared,
                        "disagreements": disagreements,
                        "promotable": promotable,
                    }
                )
    return out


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
