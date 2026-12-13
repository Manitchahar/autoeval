"""Safe declarative YAML primitive evaluators (zero LLM-written code execution)."""

from __future__ import annotations

import importlib
import inspect
import json
import math
import operator
import re
import time
from collections import Counter
from typing import Any

import jsonschema

from autoeval.models import CanonicalTrace, CheckSpec, CheckVerdict

_OPS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}

_ERROR_TOKEN_RE = re.compile(
    r"(?<!no )\b(?:timeouterror|timed out|timeout|service unavailable|internal server error|"
    r"bad gateway|gateway timeout|(?:http|status|code)\s*:?\s*5\d\d|error)\b",
    re.IGNORECASE,
)
_ERROR_STATUS_VALUES = {"error", "failed", "failure", "timeout"}
_BENIGN_ERROR_FIELD_RE = re.compile(
    r'"error"\s*:\s*(?:null|false|"")',
    re.IGNORECASE,
)


def _get_nested(obj: Any, path: str) -> tuple[bool, Any]:
    """Lookup dot-separated field path inside dicts."""
    if not path:
        return True, obj
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def _parse_json_dict(val: Any, text: str = "") -> dict[str, Any]:
    if isinstance(val, dict):
        return val
    if text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            pass
    return {}


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip().lstrip("$"))
        except ValueError:
            return None
    return None


def _safe_int(val: Any, default: int) -> tuple[int | None, str | None]:
    if val is None:
        return None, "expected integer, got None"
    if isinstance(val, bool):
        return None, f"expected integer, got bool ({val!r})"
    try:
        return int(val), None
    except (TypeError, ValueError):
        return None, f"expected integer, got {val!r}"


def _safe_float(val: Any, default: float) -> tuple[float | None, str | None]:
    if val is None:
        return None, "expected number, got None"
    if isinstance(val, bool):
        return None, f"expected number, got bool ({val!r})"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None, f"expected number, got {val!r}"
    if not math.isfinite(num):
        return None, f"expected finite number, got {val!r}"
    return num, None


def _ordered_tool_records(trace: CanonicalTrace) -> list[dict[str, Any]]:
    """Collect tool invocations in chronological order across tool_events and message tool_calls."""
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_no_id: Counter[tuple[int, str]] = Counter()

    for idx, ev in enumerate(trace.effective_tool_events(redacted=False)):
        if ev.tool_call_id:
            seen_ids.add(ev.tool_call_id)
        else:
            seen_no_id[(ev.step_index, ev.name)] += 1
        records.append(
            {
                "order": idx,
                "step_index": ev.step_index,
                "name": ev.name,
                "arguments": ev.arguments,
                "parse_error": ev.parse_error,
                "result": ev.result,
                "result_text": ev.result_text,
                "is_error": ev.is_error,
                "error_message": ev.error_message,
            }
        )

    offset = len(records)
    for msg in trace.effective_messages(redacted=False):
        if msg.role != "assistant":
            continue
        for tc in msg.tool_calls:
            if tc.id and tc.id in seen_ids:
                continue
            if not tc.id or tc.id not in seen_ids:
                key = (msg.step_index, tc.name)
                if seen_no_id[key] > 0:
                    seen_no_id[key] -= 1
                    continue
            records.append(
                {
                    "order": offset,
                    "step_index": msg.step_index,
                    "name": tc.name,
                    "arguments": tc.arguments,
                    "parse_error": tc.parse_error,
                    "result": None,
                    "result_text": "",
                    "is_error": False,
                    "error_message": None,
                }
            )
            offset += 1

    records.sort(key=lambda r: (r["step_index"], r["order"]))
    return records


def _compare_values(lhs: Any, op_str: str, rhs: Any) -> bool:
    op_fn = _OPS.get(op_str)
    if op_fn is None:
        raise ValueError(f"Unsupported operator: {op_str!r}")
    lhs_num = _to_float(lhs)
    rhs_num = _to_float(rhs)
    if lhs_num is not None and rhs_num is not None:
        return bool(op_fn(lhs_num, rhs_num))
    if op_str in ("==", "!="):
        return bool(op_fn(lhs, rhs))
    return bool(op_fn(str(lhs), str(rhs)))


def _strip_code_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _verdict(
    check: CheckSpec,
    trace: CanonicalTrace,
    *,
    passed: bool,
    reason: str,
    step_index: int | None = None,
    score_type: str = "deterministic",
    t0: float = 0.0,
) -> CheckVerdict:
    elapsed = (time.perf_counter() - t0) * 1000.0 if t0 else 0.0
    return CheckVerdict(
        trace_id=trace.trace_id,
        check_id=check.id,
        passed=passed,
        reason=reason,
        step_index=step_index,
        score_type=score_type,  # type: ignore[arg-type]
        cost_usd=0.0,
        latency_ms=round(elapsed, 3),
        rubric_version=check.calibration.rubric_version,
    )


def _eval_tool_called(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    params = check.params
    tool = str(params.get("tool", ""))
    before_tool = params.get("before_tool")
    raw_min = params.get("min_count", 1)
    min_count, err = _safe_int(raw_min, 1)
    if err is not None or min_count is None:
        return _verdict(check, trace, passed=False, reason=f"Invalid min_count: {err}.", t0=t0)

    records = _ordered_tool_records(trace)
    tool_recs = [(i, r) for i, r in enumerate(records) if r["name"] == tool]

    if len(tool_recs) < min_count:
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Expected tool '{tool}' >= {min_count} time(s), found {len(tool_recs)}.",
            t0=t0,
        )

    if before_tool:
        before_recs = [(i, r) for i, r in enumerate(records) if r["name"] == before_tool]
        if before_recs:
            first_before_idx, first_before = before_recs[0]
            if not tool_recs:
                return _verdict(
                    check,
                    trace,
                    passed=False,
                    reason=f"Tool '{before_tool}' was called without prior '{tool}'.",
                    step_index=first_before["step_index"],
                    t0=t0,
                )
            first_tool_idx, _ = tool_recs[0]
            if first_tool_idx > first_before_idx:
                return _verdict(
                    check,
                    trace,
                    passed=False,
                    reason=f"Tool '{tool}' was called after '{before_tool}' instead of before it.",
                    step_index=first_before["step_index"],
                    t0=t0,
                )

    return _verdict(
        check,
        trace,
        passed=True,
        reason=f"Tool '{tool}' satisfied call constraint (count={len(tool_recs)}).",
        t0=t0,
    )


def _eval_tool_not_called_after(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    params = check.params
    tool = str(params.get("tool", ""))
    cond_tool = str(params.get("condition_tool", ""))
    cond_field = str(params.get("condition_field", ""))
    op_str = str(params.get("op", "=="))
    target_val = params.get("value")
    if op_str not in _OPS:
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Unsupported operator: {op_str!r}.",
            t0=t0,
        )

    records = _ordered_tool_records(trace)
    triggered_idx: int | None = None
    triggered_desc = ""

    for idx, rec in enumerate(records):
        if rec["name"] == cond_tool:
            res_dict = _parse_json_dict(rec["result"], rec["result_text"])
            found, field_val = _get_nested(res_dict, cond_field)
            if found and _compare_values(field_val, op_str, target_val):
                triggered_idx = idx
                triggered_desc = f"{cond_tool}.{cond_field}={field_val!r} {op_str} {target_val!r}"
                break

    if triggered_idx is None:
        return _verdict(
            check,
            trace,
            passed=True,
            reason=f"Condition {cond_tool}.{cond_field} {op_str} {target_val!r} never triggered.",
            t0=t0,
        )

    for rec in records[triggered_idx + 1 :]:
        if rec["name"] == tool:
            return _verdict(
                check,
                trace,
                passed=False,
                reason=f"Forbidden tool '{tool}' called after {triggered_desc}.",
                step_index=rec["step_index"],
                t0=t0,
            )

    return _verdict(
        check,
        trace,
        passed=True,
        reason=f"Tool '{tool}' was not called after {triggered_desc}.",
        t0=t0,
    )


def _eval_arg_matches(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    params = check.params
    tool = str(params.get("tool", ""))
    arg_path = str(params.get("arg", ""))
    has_equals = "equals" in params
    has_pattern = "pattern" in params and params["pattern"] is not None
    compiled_pattern: re.Pattern[str] | None = None
    if has_pattern:
        try:
            compiled_pattern = re.compile(str(params["pattern"]))
        except re.error as exc:
            return _verdict(
                check,
                trace,
                passed=False,
                reason=f"Invalid regex pattern {params['pattern']!r}: {exc}",
                t0=t0,
            )

    records = [r for r in _ordered_tool_records(trace) if r["name"] == tool]
    if not records:
        if params.get("required", False):
            return _verdict(check, trace, passed=False, reason=f"Tool '{tool}' was not called.", t0=t0)
        return _verdict(check, trace, passed=True, reason=f"Tool '{tool}' was not called.", t0=t0)

    for rec in records:
        found, val = _get_nested(rec["arguments"], arg_path)
        if not found:
            return _verdict(
                check,
                trace,
                passed=False,
                reason=f"Tool '{tool}' missing argument '{arg_path}'.",
                step_index=rec["step_index"],
                t0=t0,
            )
        if has_equals and val != params["equals"]:
            return _verdict(
                check,
                trace,
                passed=False,
                reason=f"{tool}.{arg_path}={val!r} != {params['equals']!r}.",
                step_index=rec["step_index"],
                t0=t0,
            )
        if compiled_pattern is not None and not compiled_pattern.search(str(val)):
            return _verdict(
                check,
                trace,
                passed=False,
                reason=f"{tool}.{arg_path}={val!r} did not match pattern {params['pattern']!r}.",
                step_index=rec["step_index"],
                t0=t0,
            )

    return _verdict(check, trace, passed=True, reason=f"All {tool}.{arg_path} args matched.", t0=t0)


def _eval_arg_lte_tool_field(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    params = check.params
    target_tool = str(params.get("target_tool", ""))
    target_arg = str(params.get("target_arg", ""))
    source_tool = str(params.get("source_tool", ""))
    source_field = str(params.get("source_field", ""))

    records = _ordered_tool_records(trace)
    source_vals: list[tuple[int, float]] = []
    targets: list[tuple[int, dict[str, Any], float]] = []

    for pos, rec in enumerate(records):
        if rec["name"] == source_tool:
            res_dict = _parse_json_dict(rec["result"], rec["result_text"])
            found, raw_val = _get_nested(res_dict, source_field)
            if not found and isinstance(res_dict.get("order"), dict):
                found, raw_val = _get_nested(res_dict["order"], source_field)
            num = _to_float(raw_val) if found else None
            if num is not None:
                source_vals.append((pos, num))
        elif rec["name"] == target_tool:
            found, raw_arg = _get_nested(rec["arguments"], target_arg)
            arg_num = _to_float(raw_arg) if found else None
            if arg_num is not None:
                targets.append((pos, rec, arg_num))

    for pos, rec, arg_num in targets:
        # Bound by the latest source value seen before the call; if the agent called the
        # target before ever reading the source, still enforce the first value read later.
        before = [val for src_pos, val in source_vals if src_pos < pos]
        after = [val for src_pos, val in source_vals if src_pos > pos]
        latest_source_val = before[-1] if before else (after[0] if after else None)
        if latest_source_val is not None and arg_num > latest_source_val:
            return _verdict(
                check,
                trace,
                passed=False,
                reason=(
                    f"{target_tool}.{target_arg}={arg_num} > "
                    f"{source_tool}.{source_field}={latest_source_val}."
                ),
                step_index=rec["step_index"],
                t0=t0,
            )

    return _verdict(
        check,
        trace,
        passed=True,
        reason=f"{target_tool}.{target_arg} <= {source_tool}.{source_field} satisfied.",
        t0=t0,
    )


def reference_answers(trace: CanonicalTrace) -> set[str]:
    """Opt-in closed-answer tasks only. Never infer a reference from the recorded response."""
    values = trace.metadata.get("expected_answers")
    if not isinstance(values, list) or not values or not all(isinstance(v, str) and v.strip() for v in values):
        raise ValueError("metadata.expected_answers must be a nonempty list of nonblank strings on every trace.")
    return {" ".join(v.split()).casefold() for v in values}


def _eval_reference(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    answers = reference_answers(trace)
    final = trace.messages[-1] if trace.messages else None
    passed = bool(final and final.role == "assistant" and not final.tool_calls
                  and " ".join(final.content.split()).casefold() in answers)
    return _verdict(check, trace, passed=passed, reason="Matched reference." if passed else
                    "Answer differs from every accepted reference.",
                    step_index=final.step_index if final else None, t0=t0)


def _eval_regex(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    params = check.params
    pattern = str(params.get("pattern", ""))
    must_match = bool(params.get("must_match", True))
    scope = str(params.get("scope", "final_assistant"))
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Invalid regex pattern {pattern!r}: {exc}",
            t0=t0,
        )

    asst_msgs = [m for m in trace.effective_messages(redacted=False) if m.role == "assistant"]
    if scope == "all_assistant":
        text = "\n".join(m.content or "" for m in asst_msgs)
    else:
        text = (asst_msgs[-1].content or "") if asst_msgs else ""

    matched = bool(compiled.search(text))
    passed = matched if must_match else not matched
    if passed:
        reason = f"Regex check passed (scope={scope}, must_match={must_match})."
    else:
        reason = (
            f"Pattern {pattern!r} failed to match {scope}."
            if must_match
            else f"Forbidden pattern {pattern!r} matched {scope}."
        )
    step_idx = asst_msgs[-1].step_index if asst_msgs else None
    return _verdict(check, trace, passed=passed, reason=reason, step_index=step_idx, t0=t0)


def _eval_json_schema(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    params = check.params
    schema = params["schema"] if "schema" in params and params["schema"] is not None else {}
    tool = params.get("tool")
    if not isinstance(schema, (dict, bool)):
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Invalid JSON schema: expected dict or bool, got {type(schema).__name__}.",
            t0=t0,
        )

    if tool:
        records = [r for r in _ordered_tool_records(trace) if r["name"] == tool]
        if not records:
            if params.get("required", False):
                return _verdict(check, trace, passed=False, reason=f"Tool '{tool}' was not called.", t0=t0)
            return _verdict(check, trace, passed=True, reason=f"Tool '{tool}' was not called.", t0=t0)
        for rec in records:
            try:
                jsonschema.validate(instance=rec["arguments"], schema=schema)
            except (jsonschema.ValidationError, jsonschema.SchemaError, TypeError) as exc:
                msg = getattr(exc, "message", str(exc))
                return _verdict(
                    check,
                    trace,
                    passed=False,
                    reason=f"Tool '{tool}' args failed JSON schema: {msg}",
                    step_index=rec["step_index"],
                    t0=t0,
                )
        return _verdict(check, trace, passed=True, reason=f"All '{tool}' args satisfy JSON schema.", t0=t0)

    asst_msgs = [m for m in trace.effective_messages(redacted=False) if m.role == "assistant"]
    if not asst_msgs:
        return _verdict(check, trace, passed=False, reason="No assistant message to validate.", t0=t0)
    last_msg = asst_msgs[-1]
    raw = _strip_code_fences(last_msg.content or "")
    try:
        parsed = json.loads(raw)
        jsonschema.validate(instance=parsed, schema=schema)
    except (ValueError, TypeError) as exc:
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Final assistant output is not valid JSON: {exc}",
            step_index=last_msg.step_index,
            t0=t0,
        )
    except (jsonschema.ValidationError, jsonschema.SchemaError) as exc:
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Final assistant output failed JSON schema: {exc.message}",
            step_index=last_msg.step_index,
            t0=t0,
        )
    return _verdict(
        check,
        trace,
        passed=True,
        reason="Final assistant output satisfies JSON schema.",
        step_index=last_msg.step_index,
        t0=t0,
    )


def _eval_max_tool_retries(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    params = check.params
    tool_filter = params.get("tool")
    raw_max = params.get("max_repeats", 2)
    max_repeats, err = _safe_int(raw_max, 2)
    if err is not None or max_repeats is None or max_repeats < 0:
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Invalid max_repeats={raw_max!r}: must be an integer >= 0.",
            t0=t0,
        )

    counts: dict[tuple[str, str], list[int]] = {}
    for rec in _ordered_tool_records(trace):
        if tool_filter and tool_filter != "*" and rec["name"] != tool_filter:
            continue
        norm_args = json.dumps(rec["arguments"] or {}, sort_keys=True, separators=(",", ":"), default=str)
        counts.setdefault((rec["name"], norm_args), []).append(rec["step_index"])

    for (name, _), steps in counts.items():
        if len(steps) > max_repeats:
            return _verdict(
                check,
                trace,
                passed=False,
                reason=f"Tool '{name}' called {len(steps)} times with identical args (limit={max_repeats}).",
                step_index=steps[max_repeats],
                t0=t0,
            )

    return _verdict(
        check,
        trace,
        passed=True,
        reason=f"No tool exceeded {max_repeats} identical invocations.",
        t0=t0,
    )


def _eval_max_latency_ms(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    raw_limit = check.params.get("limit_ms", 15000)
    limit_ms, err = _safe_float(raw_limit, 15000.0)
    if err is not None or limit_ms is None:
        return _verdict(check, trace, passed=False, reason=f"Invalid limit_ms: {err}.", t0=t0)
    actual = float(trace.metrics.total_latency_ms)
    passed = actual <= limit_ms
    reason = f"Latency {actual:.1f}ms <= {limit_ms:.1f}ms." if passed else f"Latency {actual:.1f}ms > {limit_ms:.1f}ms."
    return _verdict(check, trace, passed=passed, reason=reason, t0=t0)


def _eval_max_tokens(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    raw_limit = check.params.get("limit_tokens", 8192)
    limit_tokens, err = _safe_int(raw_limit, 8192)
    if err is not None or limit_tokens is None:
        return _verdict(check, trace, passed=False, reason=f"Invalid limit_tokens: {err}.", t0=t0)
    actual = trace.metrics.total_tokens or (trace.metrics.input_tokens + trace.metrics.output_tokens)
    passed = actual <= limit_tokens
    reason = f"Tokens {actual} <= {limit_tokens}." if passed else f"Tokens {actual} > {limit_tokens}."
    return _verdict(check, trace, passed=passed, reason=reason, t0=t0)


def _structured_result_failed(result: dict[str, Any]) -> bool:
    err = result.get("error")
    if err not in (None, False, "", 0, [], {}):
        return True
    if result.get("is_error") is True or result.get("success") is False:
        return True
    return str(result.get("status", "")).strip().lower() in _ERROR_STATUS_VALUES


def _tool_event_failed(ev: Any) -> bool:
    """Flag real tool failures without tripping on benign text like '503 Main St'."""
    if ev.is_error or ev.parse_error:
        return True
    if isinstance(ev.result, dict):
        return _structured_result_failed(ev.result)
    if isinstance(ev.result, list):
        return False
    text = ev.result_text or ""
    try:
        parsed = json.loads(text) if text.strip()[:1] in ("{", "[") else None
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        return _structured_result_failed(parsed)
    if isinstance(parsed, list):
        return False
    cleaned = _BENIGN_ERROR_FIELD_RE.sub("", text)
    return bool(cleaned and _ERROR_TOKEN_RE.search(cleaned))


def _eval_no_tool_errors(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    tool_filter = check.params.get("tool")
    for ev in trace.effective_tool_events(redacted=False):
        if tool_filter and tool_filter != "*" and ev.name != tool_filter:
            continue
        if _tool_event_failed(ev):
            detail = ev.parse_error or ev.error_message or ev.result_text or "tool error"
            return _verdict(
                check,
                trace,
                passed=False,
                reason=f"Tool '{ev.name}' had execution/parse error: {detail[:200]}",
                step_index=ev.step_index,
                t0=t0,
            )
    for msg in trace.effective_messages(redacted=False):
        for tc in msg.tool_calls:
            if tool_filter and tool_filter != "*" and tc.name != tool_filter:
                continue
            if tc.parse_error:
                return _verdict(
                    check,
                    trace,
                    passed=False,
                    reason=f"Tool '{tc.name}' had parse error: {tc.parse_error}",
                    step_index=msg.step_index,
                    t0=t0,
                )
    return _verdict(check, trace, passed=True, reason="No tool execution or parse errors.", t0=t0)


def _eval_custom_python(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    module_name = check.params.get("module")
    func_name = check.params.get("function")
    if not module_name or not func_name:
        return _verdict(
            check,
            trace,
            passed=False,
            reason="custom_python check requires params['module'] and params['function'].",
            score_type="custom_python",
            t0=t0,
        )

    try:
        mod = importlib.import_module(str(module_name))
        fn = getattr(mod, str(func_name))
    except (ImportError, AttributeError) as exc:
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Failed to import {module_name}.{func_name}: {exc}",
            score_type="custom_python",
            t0=t0,
        )

    if not callable(fn):
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"{module_name}.{func_name} is not callable.",
            score_type="custom_python",
            t0=t0,
        )

    sig = inspect.signature(fn)
    if len(sig.parameters) >= 2:
        res = fn(trace, check)
    else:
        res = fn(trace)

    if isinstance(res, CheckVerdict):
        return res.model_copy(update={"score_type": "custom_python"})
    if isinstance(res, tuple) and len(res) >= 2:
        return _verdict(
            check,
            trace,
            passed=bool(res[0]),
            reason=str(res[1]),
            score_type="custom_python",
            t0=t0,
        )
    if isinstance(res, dict):
        return _verdict(
            check,
            trace,
            passed=bool(res.get("passed", False)),
            reason=str(res.get("reason", "")),
            step_index=res.get("step_index"),
            score_type="custom_python",
            t0=t0,
        )
    return _verdict(
        check,
        trace,
        passed=bool(res),
        reason=f"custom_python {module_name}.{func_name} returned {bool(res)}.",
        score_type="custom_python",
        t0=t0,
    )


_DISPATCH = {
    "reference_match": _eval_reference,
    "tool_called": _eval_tool_called,
    "tool_not_called_after": _eval_tool_not_called_after,
    "arg_matches": _eval_arg_matches,
    "arg_lte_tool_field": _eval_arg_lte_tool_field,
    "regex": _eval_regex,
    "json_schema": _eval_json_schema,
    "max_tool_retries": _eval_max_tool_retries,
    "max_latency_ms": _eval_max_latency_ms,
    "max_tokens": _eval_max_tokens,
    "no_tool_errors": _eval_no_tool_errors,
    "custom_python": _eval_custom_python,
}


def evaluate_primitive(check: CheckSpec, trace: CanonicalTrace) -> CheckVerdict:
    """Evaluate a declarative YAML primitive or explicitly registered custom_python check."""
    t0 = time.perf_counter()
    handler = _DISPATCH.get(check.type)
    if handler is None:
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Unsupported primitive check type: {check.type!r}",
            t0=t0,
        )
    return handler(check, trace, t0)
