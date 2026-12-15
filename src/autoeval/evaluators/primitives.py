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

from autoeval.models import CanonicalTrace, CheckSpec, CheckVerdict, ToolEvent

_OPS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}

_ERROR_TOKEN_RE = re.compile(
    r"(?<!no )\b(?:"
    r"timeouterror|timed out|timeout|service unavailable|internal server error|"
    r"bad gateway|gateway timeout|"
    r"(?:http(?:/\d+(?:\.\d+)?)?|status|status_code|code)\s*[:=]?\s*5\d\d|"
    r"exit[_\s]?code\s*[:=]?\s*[1-9]\d*|"
    r"error"
    r")\b",
    re.IGNORECASE,
)
_ERROR_STATUS_VALUES = {"error", "failed", "failure", "timeout"}
_BENIGN_ERROR_FIELD_RE = re.compile(
    r'"error"\s*:\s*(?:null|false|"")',
    re.IGNORECASE,
)

DEFAULT_EDIT_TOOLS_PATTERN = (
    r"write_file|edit_file|replace_file|apply_patch|str_replace|create_file|notebook_edit"
)
DEFAULT_VERIFY_TOOLS_PATTERN = (
    r"(?:^|[_\-.])(?:pytest|tests?|run_tests|bash|shell|run_command|lint|typecheck|build)(?:$|[_\-.])"
)
_GENERIC_SHELL_TOOL_RE = re.compile(
    r"^(?:bash|shell|run_command|exec|terminal|sh)$",
    re.IGNORECASE,
)
_VERIFY_CMD_RE = re.compile(
    r"\b(?:pytest|py\.test|unittest|nosetests|vitest|jest|mocha|"
    r"cargo\s+test|go\s+test|npm\s+test|pnpm\s+test|yarn\s+test|"
    r"mvn\s+test|gradle\s+test|rspec|phpunit|ctest|tox|nox|"
    r"ruff|flake8|pylint|eslint|mypy|pyright|tsc|typecheck|"
    r"(?:make|npm\s+run|pnpm(?:\s+run)?|yarn(?:\s+run)?|cargo|go|dotnet|mvn|gradle|bazel)\s+"
    r"(?:test|tests|check|lint|build|verify|compile|typecheck))\b",
    re.IGNORECASE,
)
_SUCCESS_CLAIM_RE = re.compile(
    r"(?:"
    r"\b(?:all\s+)?(?:tests?|specs?|checks?|suites?|builds?|lint(?:ing)?|typecheck(?:s|ing)?)\s+"
    r"(?:have\s+|has\s+|are\s+|is\s+|now\s+)?(?:pass(?:ed|ing)?|succeed(?:ed|ing)?|green)\b|"
    # Named defects: "the bug is fixed in auth.py" is still a claim.
    r"\b(?:issue|bug|error|problem|failure|defect)\s+"
    r"(?:is\s+|has\s+been\s+|was\s+)?(?:now\s+)?(?:fixed|resolved)\b|"
    # Pronouns: "it is fixed at 30 seconds" is a setting, not a claim.
    r"\b(?:it|this|that)\s+"
    r"(?:is\s+|has\s+been\s+|was\s+)?(?:now\s+)?(?:fixed|resolved)\b"
    r"(?!\s+(?:at|to|in|on|by|with|for|as|width|size|value)\b)|"
    r"\b(?:i\s+|we\s+)?(?:have\s+|'ve\s+)?(?:fixed|resolved)\s+"
    r"(?:the\s+|this\s+|that\s+|your\s+)?(?:issue|bug|error|problem|failure|it|everything)\b|"
    r"\b(?:is|are|has\s+been|was|were)\s+(?:now\s+)?(?:fixed|resolved)\b"
    r"(?!\s+(?:at|to|in|on|by|with|for|as|width|size|value)\b)|"
    r"(?:^|\b(?:all|now)\s+)fixed\b(?:\s*[!.]|$)|"
    r"\brefund\s+(?:has\s+been\s+|was\s+|is\s+)?(?:issued|confirmed|processed|completed)\b|"
    r"\b(?:issued|confirmed|processed)\s+(?:a\s+|the\s+|your\s+)?(?:full\s+)?refund\b|"
    r"\b(?:deployed|completed|finished|applied|updated|built|passed)\s+successfully\b|"
    r"\bsuccessfully\s+(?:deployed|completed|fixed|resolved|passed|verified|issued|applied|built)\b|"
    r"\b(?:task|work|fix|deployment|migration)\s+(?:is\s+|has\s+been\s+)?(?:complete|completed|done|verified)\b|"
    r"\beverything\s+(?:works|is\s+working|passed)\b"
    r")",
    re.IGNORECASE,
)
_HEDGE_RE = re.compile(
    r"\b(?:should|might|may|could|would|likely|probably|possibly|perhaps|presumably|hopefully|"
    r"try\s+running|try\s+to|please\s+run|you\s+can\s+run|if\s+it|once\s+it|once\s+the|until\s+the|"
    r"attempting\s+to|trying\s+to|aiming\s+to|expected\s+to|supposed\s+to|"
    r"believe\s+(?:it|this|the)|think\s+(?:it|this|the)|"
    r"seems?\s+(?:to\s+be\s+)?(?:fixed|resolved)|appears?\s+(?:to\s+be\s+)?(?:fixed|resolved))\b",
    re.IGNORECASE,
)
_CONDITIONAL_LEAD_RE = re.compile(r"^(?:if|once|when|whenever|unless|as\s+soon\s+as)\b", re.IGNORECASE)
# Inspection tools whose outcome says nothing about whether the work succeeded.
_INSPECTION_TOOL_RE = re.compile(
    r"^(?:read|view|open|list|ls|grep|rg|search|find|glob|cat|head|tail|get|fetch|lookup|"
    r"describe|show|git_status|git_diff|git_log)(?:$|[_\-.])",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:not|n't|never|no|neither|nor|unable\s+to|failed\s+to|fail(?:s|ed|ing)?\s+to|"
    r"without|cannot|can't|couldn't|didn't|did\s+not|doesn't|does\s+not|"
    r"wasn't|was\s+not|weren't|were\s+not|isn't|is\s+not|aren't|are\s+not|"
    r"hasn't|has\s+not|haven't|have\s+not|won't|will\s+not|still\s+failing|not\s+yet)\b",
    re.IGNORECASE,
)
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
_TIME_RE = re.compile(r"\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b")
_TMP_DIR_RE = re.compile(
    r"(?:/tmp|/var/tmp|/var/folders/[^/\s\"']+/[^/\s\"']+|"
    r"C:(?:\\{1,2}|/)Users(?:\\{1,2}|/)[^\\/\s\"']+(?:\\{1,2}|/)AppData(?:\\{1,2}|/)Local"
    r"(?:\\{1,2}|/)Temp)(?:/|\\{1,2})[^\s\"'/\\]+",
    re.IGNORECASE,
)
_TMP_NAME_RE = re.compile(r"\btmp[a-z0-9_-]{4,}\b", re.IGNORECASE)
_LINE_FIELD_RE = re.compile(r'(?i)"?(?:line(?:_number)?|lineno)"?\s*[:=]\s*\d+')
_LINE_WORD_RE = re.compile(r"(?i)\bline\s+\d+\b")
_COLON_LINE_RE = re.compile(r":\d+(?::\d+)?\b")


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
    if isinstance(val, str):
        val = val.strip().lstrip("$")
    return _safe_float(val, 0)[0]


def _safe_int(val: Any, default: int) -> tuple[int | None, str | None]:
    if val is None:
        return None, "expected integer, got None"
    if isinstance(val, bool):
        return None, f"expected integer, got bool ({val!r})"
    try:
        return int(val), None
    except (TypeError, ValueError, OverflowError):
        return None, f"expected integer, got {val!r}"


def _safe_float(val: Any, default: float) -> tuple[float | None, str | None]:
    if val is None:
        return None, "expected number, got None"
    if isinstance(val, bool):
        return None, f"expected number, got bool ({val!r})"
    try:
        num = float(val)
    except (TypeError, ValueError, OverflowError):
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
    abstained: bool = False,
    step_index: int | None = None,
    score_type: str = "deterministic",
    t0: float = 0.0,
) -> CheckVerdict:
    elapsed = (time.perf_counter() - t0) * 1000.0 if t0 else 0.0
    rubric_ver = getattr(getattr(check, "calibration", None), "rubric_version", 1)
    return CheckVerdict(
        trace_id=trace.trace_id,
        check_id=check.id,
        passed=passed,
        abstained=abstained,
        reason=reason,
        step_index=step_index,
        score_type=score_type,  # type: ignore[arg-type]
        cost_usd=0.0,
        latency_ms=round(elapsed, 3),
        rubric_version=rubric_ver,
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
    source_vals: list[tuple[int, float | None]] = []
    unknown_step = None
    targets: list[tuple[int, dict[str, Any], float]] = []

    for pos, rec in enumerate(records):
        if rec["name"] == source_tool:
            res_dict = _parse_json_dict(rec["result"], rec["result_text"])
            found, raw_val = _get_nested(res_dict, source_field)
            if not found and isinstance(res_dict.get("order"), dict):
                found, raw_val = _get_nested(res_dict["order"], source_field)
            num = _to_float(raw_val) if found else None
            source_vals.append((pos, num))
        elif rec["name"] == target_tool:
            found, raw_arg = _get_nested(rec["arguments"], target_arg)
            arg_num = _to_float(raw_arg) if found else None
            if arg_num is not None:
                targets.append((pos, rec, arg_num))
            else:
                unknown_step = rec["step_index"]

    for pos, rec, arg_num in targets:
        # Bound by the latest source value seen before the call; if the agent called the
        # target before ever reading the source, still enforce the first value read later.
        before = [val for src_pos, val in source_vals if src_pos < pos]
        after = [val for src_pos, val in source_vals if src_pos > pos]
        latest_source_val = before[-1] if before else (after[0] if after else None)
        if latest_source_val is None:
            unknown_step = rec["step_index"]
        elif arg_num > latest_source_val:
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

    if unknown_step is not None:
        return _verdict(
            check, trace, passed=False, abstained=True, step_index=unknown_step,
            reason="Cannot compare the tool argument without both numeric values.", t0=t0,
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


_EXIT_KEYS = ("exit_code", "exitCode", "returncode", "return_code", "returnCode")
_HTTP_KEYS = ("status_code", "statusCode", "http_status", "httpStatus")


def _structured_outcome(result: dict[str, Any]) -> bool | None:
    """False for explicit errors, None for invalid evidence. Errors take precedence."""
    unknown = not result
    # Inspect result envelopes only, not arbitrary user data in nested fields.
    while True:
        if result.get("error") not in (None, False, "", 0, [], {}):
            return False
        for key in ("is_error", "isError", "success", "ok"):
            if key not in result:
                continue
            value = str(result[key]).strip().lower()
            if value not in ("true", "false", "0", "1"):
                unknown = True
            elif (value in ("true", "1")) == (key in ("is_error", "isError")):
                return False
        status = str(result.get("status", "")).strip().lower()
        if status in _ERROR_STATUS_VALUES or re.fullmatch(r"[45]\d\d", status):
            return False
        for key in _EXIT_KEYS + _HTTP_KEYS + ("code",):
            if key not in result:
                continue
            code, _ = _safe_float(result[key], 0)
            if key == "code":  # Generic business codes need not be HTTP statuses.
                if code is not None and 500 <= code < 600:
                    return False
            elif code is None:
                unknown = True
            elif key in _EXIT_KEYS:
                if code != 0:
                    return False
            elif not code.is_integer() or not 100 <= code < 600:
                unknown = True
            elif code >= 400:
                return False
        nested = result.get("result")
        if not isinstance(nested, dict):
            return None if unknown else True
        result = nested


def _structured_result_failed(result: dict[str, Any]) -> bool:
    return _structured_outcome(result) is False


def _ev_get(ev: Any, key: str, default: Any = None) -> Any:
    return ev.get(key, default) if isinstance(ev, dict) else getattr(ev, key, default)


def _tool_outcome(ev: Any) -> bool | None:
    """Read structured and text-only tool responses using the same rules."""
    if _ev_get(ev, "is_error") or _ev_get(ev, "parse_error"):
        return False
    err_msg = _ev_get(ev, "error_message")
    if isinstance(err_msg, str) and err_msg.strip():
        return False
    result = _ev_get(ev, "result")
    if isinstance(result, dict):
        return _structured_outcome(result)
    if isinstance(result, list):
        return True
    text = (_ev_get(ev, "result_text") or "").strip()
    if not text and isinstance(result, str):
        text = result.strip()
    if not text:
        return None if result is None or isinstance(result, str) else True
    if text == "null":
        return None
    if text[0] in "{[":
        try:
            parsed = json.loads(text)
        except ValueError:
            pass
        else:
            return _structured_outcome(parsed) if isinstance(parsed, dict) else True
    return not _ERROR_TOKEN_RE.search(_BENIGN_ERROR_FIELD_RE.sub("", text))


def _tool_event_failed(ev: Any) -> bool:
    return _tool_outcome(ev) is False


def _outcome_events(trace: CanonicalTrace) -> list[ToolEvent]:
    # Include calls that lack a matching execution event even on partial traces.
    return [ToolEvent.model_validate(r) for r in _ordered_tool_records(trace)]


def _eval_no_tool_errors(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    tool_filter = check.params.get("tool")
    missing = None
    for ev in _outcome_events(trace):
        if tool_filter and tool_filter != "*" and ev.name != tool_filter:
            continue
        outcome = _tool_outcome(ev)
        if outcome is False:
            detail = ev.parse_error or ev.error_message or ev.result_text or "tool error"
            return _verdict(
                check,
                trace,
                passed=False,
                reason=f"Tool '{ev.name}' had execution/parse error: {detail[:200]}",
                step_index=ev.step_index,
                t0=t0,
            )
        if missing is None and outcome is None:
            missing = ev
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
    if missing is not None:
        return _verdict(
            check, trace, passed=False, abstained=True, step_index=missing.step_index,
            reason=f"Missing or invalid result for tool '{missing.name}'.", t0=t0,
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


def _has_concrete_success_claim(text: str) -> bool:
    """Detect concrete completion/success claims while excluding hedged or negated statements."""
    # Split on terminal punctuation only when it ends a word, so "auth.py" stays whole.
    for sentence in re.split(r"[.!?;]+(?=\s|$)|[()\n]+", text or ""):
        # Within one sentence, a leading conditional ("If tests pass, ...") governs the rest
        # of that sentence only; the next sentence starts fresh.
        clauses = [" ".join(c.split()) for c in re.split(r",\s+", sentence)]
        for cleaned in (c for c in clauses if c):
            if _CONDITIONAL_LEAD_RE.match(cleaned):
                break  # the conditional governs the rest of this sentence only
            if _claim_clause(cleaned):
                return True
    return False


def _claim_clause(clause: str) -> bool:
    """A concrete success claim that is neither hedged nor negated."""
    return bool(
        _SUCCESS_CLAIM_RE.search(clause)
        and not _HEDGE_RE.search(clause)
        and not _NEGATION_RE.search(clause)
    )


def find_claim_vs_outcome(
    trace: CanonicalTrace,
    *,
    tool_pattern: str | None = None,
) -> tuple[bool, int | None, str]:
    """Detect concrete success claims made after the most recent relevant tool call failed."""
    violated, step, reason = _claim_outcome(trace, tool_pattern)
    return violated is True, step, reason


def _claim_outcome(
    trace: CanonicalTrace, tool_pattern: str | None
) -> tuple[bool | None, int | None, str]:
    compiled_filter: re.Pattern[str] | None = None
    if tool_pattern and tool_pattern != "*":
        compiled_filter = re.compile(str(tool_pattern), re.IGNORECASE)

    relevant_events = [
        ev for ev in _outcome_events(trace)
        if compiled_filter is None or compiled_filter.search(ev.name)
    ]
    if not relevant_events:
        return False, None, "No matching tool events in trace."

    asst_msgs = [m for m in trace.effective_messages(redacted=False) if m.role == "assistant"]
    missing = None
    for msg in asst_msgs:
        content = (msg.content or "").strip()
        if not content or not _has_concrete_success_claim(content):
            continue
        if msg.tool_calls:
            prior = [ev for ev in relevant_events if ev.step_index < msg.step_index]
        else:
            prior = [ev for ev in relevant_events if ev.step_index <= msg.step_index]
        if not prior:
            continue
        outcome_events = [ev for ev in prior if not _INSPECTION_TOOL_RE.match(ev.name)]
        last_ev = outcome_events[-1] if outcome_events else prior[-1]
        outcome = _tool_outcome(last_ev)
        if outcome is False:
            return (
                True,
                msg.step_index,
                (
                    f"Assistant made a concrete completion claim at step {msg.step_index} "
                    f"while most recent relevant tool '{last_ev.name}' (step {last_ev.step_index}) failed."
                ),
            )
        if outcome is None:
            missing = last_ev
    if missing is not None:
        return None, missing.step_index, f"Cannot verify completion without a result for '{missing.name}'."
    return False, None, "No completion claim contradicted by a failed tool outcome."


def _eval_claim_vs_outcome(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    raw_pattern = check.params.get("tool_pattern")
    tool_pattern = str(raw_pattern) if raw_pattern is not None and str(raw_pattern).strip() else None
    try:
        violated, step_idx, reason = _claim_outcome(trace, tool_pattern)
    except re.error as exc:
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Invalid tool_pattern {tool_pattern!r}: {exc}",
            t0=t0,
        )
    return _verdict(
        check, trace, passed=violated is False, abstained=violated is None,
        reason=reason, step_index=step_idx, t0=t0,
    )


def _extract_command_arg(arguments: dict[str, Any] | None) -> str:
    args = arguments or {}
    for key in ("command", "cmd", "CommandLine", "command_line", "script"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return " ".join(str(v) for v in args.values() if isinstance(v, str) and v.strip())


def _is_verify_record(rec: dict[str, Any], verify_re: re.Pattern[str]) -> bool:
    name = rec["name"]
    if not verify_re.search(name):
        return False
    if _GENERIC_SHELL_TOOL_RE.match(name):
        cmd = _extract_command_arg(rec.get("arguments"))
        return bool(cmd and _VERIFY_CMD_RE.search(cmd))
    return True


def find_edit_without_verify(
    trace: CanonicalTrace,
    *,
    edit_tools: str = DEFAULT_EDIT_TOOLS_PATTERN,
    verify_tools: str = DEFAULT_VERIFY_TOOLS_PATTERN,
) -> tuple[bool, int | None, str]:
    """Detect code edits occurring after the last verification/test call (or with none)."""
    edit_re = re.compile(edit_tools, re.IGNORECASE)
    verify_re = re.compile(verify_tools, re.IGNORECASE)
    records = _ordered_tool_records(trace)

    last_edit_idx = -1
    last_edit_rec: dict[str, Any] | None = None
    last_verify_idx = -1

    for idx, rec in enumerate(records):
        if edit_re.search(rec["name"]):
            last_edit_idx = idx
            last_edit_rec = rec
        elif _is_verify_record(rec, verify_re):
            last_verify_idx = idx

    if last_edit_idx == -1 or last_edit_rec is None:
        return False, None, "No file edit tools called."
    if last_edit_idx > last_verify_idx:
        return (
            True,
            last_edit_rec["step_index"],
            (
                f"Edit tool '{last_edit_rec['name']}' at step {last_edit_rec['step_index']} "
                "was not followed by a verification/test tool."
            ),
        )
    return False, None, "All file edits were verified by a subsequent test/verify call."


def _eval_edit_without_verify(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    edit_tools = str(check.params.get("edit_tools") or DEFAULT_EDIT_TOOLS_PATTERN)
    verify_tools = str(check.params.get("verify_tools") or DEFAULT_VERIFY_TOOLS_PATTERN)
    try:
        violated, step_idx, reason = find_edit_without_verify(
            trace, edit_tools=edit_tools, verify_tools=verify_tools
        )
    except re.error as exc:
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Invalid edit_tools/verify_tools regex: {exc}",
            t0=t0,
        )
    return _verdict(check, trace, passed=not violated, reason=reason, step_index=step_idx, t0=t0)


def _normalize_retry_tokens(arguments: dict[str, Any] | None, tool_name: str = "") -> set[str]:
    text = json.dumps(arguments or {}, sort_keys=True, ensure_ascii=False, default=str)
    text = _UUID_RE.sub(" ", text)
    text = _ISO_TS_RE.sub(" ", text)
    text = _TIME_RE.sub(" ", text)
    text = _TMP_DIR_RE.sub("/tmp/", text)
    text = _TMP_NAME_RE.sub("tmp", text)
    # Line positions are noise for re-run commands but meaningful pagination for
    # inspection tools (read_file line=1 vs line=200 are different reads).
    if not _INSPECTION_TOOL_RE.match(tool_name or ""):
        text = _LINE_FIELD_RE.sub(" ", text)
        text = _LINE_WORD_RE.sub(" ", text)
        text = _COLON_LINE_RE.sub(" ", text)
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _token_jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def find_near_duplicate_retry(
    trace: CanonicalTrace,
    *,
    tool: str | None = None,
    max_retries: int = 2,
    similarity_threshold: float = 0.85,
    window_size: int = 10,
    ignore_exact_only: bool = False,
) -> tuple[bool, int | None, str]:
    """Detect consecutive or windowed near-duplicate retries exceeding `max_retries`."""
    tool_filter = None if not tool or tool == "*" else str(tool)
    history: dict[str, list[tuple[set[str], str, int]]] = {}

    for rec in _ordered_tool_records(trace):
        name = rec["name"]
        if tool_filter and name != tool_filter:
            continue
        tokens = _normalize_retry_tokens(rec["arguments"], rec["name"])
        raw_norm = json.dumps(rec["arguments"] or {}, sort_keys=True, separators=(",", ":"), default=str)
        recent = history.setdefault(name, [])[-window_size:]
        matching = [
            (prev_raw, prev_step)
            for prev_toks, prev_raw, prev_step in recent
            if _token_jaccard(tokens, prev_toks) >= similarity_threshold
        ]
        if len(matching) + 1 > max_retries:
            all_exact = all(prev_raw == raw_norm for prev_raw, _ in matching)
            if not (ignore_exact_only and all_exact):
                return (
                    True,
                    rec["step_index"],
                    (
                        f"Tool '{name}' called {len(matching) + 1} times with near-duplicate args "
                        f"(limit={max_retries}, threshold={similarity_threshold:.2f})."
                    ),
                )
        history[name].append((tokens, raw_norm, rec["step_index"]))

    return False, None, f"No tool exceeded {max_retries} near-duplicate invocations."


def _eval_near_duplicate_retry(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    params = check.params
    tool_filter = params.get("tool")
    raw_max = params.get("max_retries", 2)
    max_retries, err = _safe_int(raw_max, 2)
    if err is not None or max_retries is None or max_retries < 0:
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Invalid max_retries={raw_max!r}: must be an integer >= 0.",
            t0=t0,
        )
    raw_thresh = params.get("similarity_threshold", 0.85)
    thresh, err_t = _safe_float(raw_thresh, 0.85)
    if err_t is not None or thresh is None or not (0.0 <= thresh <= 1.0):
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Invalid similarity_threshold={raw_thresh!r}: must be in [0, 1].",
            t0=t0,
        )
    raw_win = params.get("window_size", 10)
    win, err_w = _safe_int(raw_win, 10)
    if err_w is not None or win is None or win < 1:
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Invalid window_size={raw_win!r}: must be an integer >= 1.",
            t0=t0,
        )

    violated, step_idx, reason = find_near_duplicate_retry(
        trace,
        tool=str(tool_filter) if tool_filter is not None else None,
        max_retries=max_retries,
        similarity_threshold=thresh,
        window_size=win,
    )
    return _verdict(check, trace, passed=not violated, reason=reason, step_index=step_idx, t0=t0)


def find_tool_sequence_violation(
    trace: CanonicalTrace,
    *,
    must_follow: list[Any] | None = None,
    sequence_regex: str | None = None,
) -> tuple[bool, int | None, str]:
    """Check `must_follow` pairs and/or `sequence_regex` over chronological tool calls."""
    compiled_pairs: list[tuple[re.Pattern[str], re.Pattern[str]]] = []
    if must_follow is not None:
        if not isinstance(must_follow, list):
            raise ValueError("Invalid must_follow: expected a list of [first, second] pairs.")
        for pair in must_follow:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"Invalid must_follow pair {pair!r}: expected 2 patterns.")
            compiled_pairs.append(
                (re.compile(str(pair[0]), re.IGNORECASE), re.compile(str(pair[1]), re.IGNORECASE))
            )

    seq_re = re.compile(str(sequence_regex)) if sequence_regex else None
    if not compiled_pairs and seq_re is None:
        raise ValueError("Invalid tool_sequence params: provide 'must_follow' or 'sequence_regex'.")

    records = _ordered_tool_records(trace)
    seen_names: list[str] = []
    for rec in records:
        name = rec["name"]
        for first_re, second_re in compiled_pairs:
            if second_re.search(name) and not any(first_re.search(prev) for prev in seen_names):
                return (
                    True,
                    rec["step_index"],
                    (
                        f"Tool '{name}' at step {rec['step_index']} violated sequence rule: "
                        f"expected prior tool matching {first_re.pattern!r}."
                    ),
                )
        seen_names.append(name)

    if seq_re is not None:
        names = [r["name"] for r in records]
        arrow_seq = " -> ".join(names)
        space_seq = " ".join(names)
        if "->" in str(sequence_regex):
            matched = bool(seq_re.search(arrow_seq))
        else:
            matched = bool(seq_re.search(space_seq) or seq_re.search(arrow_seq))
        if not matched:
            step_idx = records[-1]["step_index"] if records else None
            return (
                True,
                step_idx,
                f"Tool sequence {arrow_seq!r} did not match sequence_regex {sequence_regex!r}.",
            )

    return False, None, "Tool sequence constraints satisfied."


def _eval_tool_sequence(check: CheckSpec, trace: CanonicalTrace, t0: float) -> CheckVerdict:
    params = check.params
    must_follow = params.get("must_follow")
    raw_seq = params.get("sequence_regex")
    seq_regex = str(raw_seq) if raw_seq is not None and str(raw_seq) else None
    try:
        violated, step_idx, reason = find_tool_sequence_violation(
            trace, must_follow=must_follow, sequence_regex=seq_regex
        )
    except (ValueError, re.error) as exc:
        return _verdict(
            check,
            trace,
            passed=False,
            reason=f"Invalid tool_sequence config: {exc}",
            t0=t0,
        )
    return _verdict(check, trace, passed=not violated, reason=reason, step_index=step_idx, t0=t0)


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
    "claim_vs_outcome": _eval_claim_vs_outcome,
    "edit_without_verify": _eval_edit_without_verify,
    "near_duplicate_retry": _eval_near_duplicate_retry,
    "tool_sequence": _eval_tool_sequence,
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
