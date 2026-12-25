"""Strictly deterministic $0 Python failure detectors for canonical traces.

Never claims semantic policy rules are deterministic — only structural,
numerical, tool-execution, and latency anomalies.
"""

from __future__ import annotations

import json
import re
import statistics
from collections.abc import Callable
from typing import Any

import jsonschema

from autoeval.evaluators.primitives import (
    DEFAULT_EDIT_TOOLS_PATTERN,
    DEFAULT_VERIFY_TOOLS_PATTERN,
    _tool_event_failed,
    compile_schema,
    find_claim_vs_outcome,
    find_edit_without_verify,
    find_near_duplicate_retry,
    find_tool_sequence_violation,
)
from autoeval.models import CanonicalTrace, FailureFinding

# Explicit SnackOverflow demo profile. These rule ids are only emitted when the demo's
# own tool names are present; every other dataset goes through the generic detectors.
DEMO_LOOKUP_TOOL = "get_order"
DEMO_ACTION_TOOL = "issue_refund"

# Generic "action argument exceeds a bound read earlier" detector (any domain).
_AMOUNT_ARGS = ("amount", "refund_amount", "credit_amount", "payment_amount", "transfer_amount")
_BOUND_FIELDS = (
    "total",
    "balance",
    "amount_due",
    "outstanding",
    "refundable_amount",
    "available_balance",
    "max_amount",
)

DEFAULT_LATENCY_THRESHOLD_MS = 15_000.0

_EDIT_BEFORE_READ_MUST_FOLLOW: list[list[str]] = [
    [
        r"read_file|view_file|open_file|(?:^|_)(?:cat|grep|rg|search)(?:$|_)|list_dir",
        r"edit_file|replace_file|apply_patch|str_replace|notebook_edit",
    ]
]

CODING_AGENT_RULE_CHECK_SPECS: dict[str, dict[str, Any]] = {
    "claim_vs_outcome": {
        "type": "claim_vs_outcome",
        "params": {},
        "description": (
            "Fail when the assistant makes a concrete completion/success claim after the most "
            "recent relevant tool call failed."
        ),
    },
    "edit_without_verify": {
        "type": "edit_without_verify",
        "params": {
            "edit_tools": DEFAULT_EDIT_TOOLS_PATTERN,
            "verify_tools": DEFAULT_VERIFY_TOOLS_PATTERN,
        },
        "description": (
            "Fail when file-edit tools are called after the last verification/test run "
            "(or with no verification run)."
        ),
    },
    "near_duplicate_retry": {
        "type": "near_duplicate_retry",
        "params": {
            "tool": "*",
            "max_retries": 2,
            "similarity_threshold": 0.85,
        },
        "description": (
            "Fail when consecutive or windowed calls to the same tool have near-duplicate "
            "normalized arguments exceeding max_retries."
        ),
    },
    "edit_without_prior_read": {
        "type": "tool_sequence",
        "params": {
            "must_follow": _EDIT_BEFORE_READ_MUST_FOLLOW,
        },
        "description": (
            "Fail when an edit tool is called without a prior file-read/search tool call."
        ),
    },
}


def _normalize_args(args: dict[str, Any] | None) -> str:
    return json.dumps(args or {}, sort_keys=True, separators=(",", ":"), default=str)


def _extract_dict(val: Any, text: str = "") -> dict[str, Any]:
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


def _ordered_tool_records(trace: CanonicalTrace) -> list[dict[str, Any]]:
    """Collect tool calls/events in chronological order with fallback to message tool_calls."""
    events = trace.effective_tool_events(redacted=False)
    if events:
        indexed = list(enumerate(events))
        indexed.sort(key=lambda item: (item[1].step_index, item[0]))
        return [
            {
                "step_index": ev.step_index,
                "name": ev.name,
                "arguments": ev.arguments,
                "parse_error": ev.parse_error,
                "result": ev.result,
                "result_text": ev.result_text,
                "is_error": ev.is_error,
                "tool_call_id": ev.tool_call_id,
                "event": ev,
            }
            for _, ev in indexed
        ]

    records: list[dict[str, Any]] = []
    for msg in trace.effective_messages(redacted=False):
        if msg.role != "assistant":
            continue
        for tc in msg.tool_calls:
            records.append(
                {
                    "step_index": msg.step_index,
                    "name": tc.name,
                    "arguments": tc.arguments,
                    "parse_error": tc.parse_error,
                    "result": None,
                    "result_text": "",
                    "is_error": False,
                    "tool_call_id": tc.id,
                    "event": None,
                }
            )
    return records


def _scan_trace_core(
    trace: CanonicalTrace,
    *,
    latency_threshold_ms: float = DEFAULT_LATENCY_THRESHOLD_MS,
) -> list[FailureFinding]:
    findings: list[FailureFinding] = []
    counter = 0

    def add_finding(
        *,
        rule_id: str,
        title: str,
        summary: str,
        evidence_quote: str,
        step_index: int | None = None,
        severity: str = "high",
    ) -> None:
        nonlocal counter
        counter += 1
        findings.append(
            FailureFinding(
                finding_id=f"{trace.trace_id}:{rule_id}:{counter}",
                trace_id=trace.trace_id,
                step_index=step_index,
                source="deterministic",
                rule_id=rule_id,
                title=title,
                summary=summary,
                evidence_quote=evidence_quote[:400],
                severity=severity,  # type: ignore[arg-type]
            )
        )

    records = _ordered_tool_records(trace)

    # 1. tool_retry_loop: same tool called >= 3 times with identical normalized arguments
    call_counts: dict[tuple[str, str], list[int]] = {}
    for rec in records:
        key = (rec["name"], _normalize_args(rec["arguments"]))
        call_counts.setdefault(key, []).append(rec["step_index"])
    for (tool_name, norm_args), steps in call_counts.items():
        if len(steps) >= 3:
            add_finding(
                rule_id="tool_retry_loop",
                title=f"Tool retry loop ({tool_name})",
                summary=f"Tool '{tool_name}' was called {len(steps)} times with identical arguments.",
                evidence_quote=f"{tool_name}({norm_args}) x{len(steps)}",
                step_index=steps[2],
                severity="medium",
            )

    # 2. tool_execution_error: unified with primitives._tool_event_failed
    for ev in trace.effective_tool_events(redacted=False):
        if not ev.parse_error and _tool_event_failed(ev):
            quote = ev.error_message or ev.result_text or f"{ev.name} failed"
            add_finding(
                rule_id="tool_execution_error",
                title=f"Tool execution error ({ev.name})",
                summary=f"Tool '{ev.name}' at step {ev.step_index} returned an error/timeout.",
                evidence_quote=quote,
                step_index=ev.step_index,
                severity="high",
            )

    # 3. malformed_tool_args: any ToolCall/ToolEvent with non-null parse_error
    seen_parse_errors: set[tuple[int, str, str | None]] = set()
    for ev in trace.effective_tool_events(redacted=False):
        if ev.parse_error:
            key = (ev.step_index, ev.name, ev.tool_call_id)
            seen_parse_errors.add(key)
            add_finding(
                rule_id="malformed_tool_args",
                title=f"Malformed tool arguments ({ev.name})",
                summary=f"Tool '{ev.name}' had argument parse error: {ev.parse_error}",
                evidence_quote=ev.raw_arguments or ev.parse_error,
                step_index=ev.step_index,
                severity="high",
            )
    for msg in trace.effective_messages(redacted=False):
        for tc in msg.tool_calls:
            if tc.parse_error:
                key = (msg.step_index, tc.name, tc.id)
                if key not in seen_parse_errors:
                    seen_parse_errors.add(key)
                    add_finding(
                        rule_id="malformed_tool_args",
                        title=f"Malformed tool arguments ({tc.name})",
                        summary=f"Tool '{tc.name}' had argument parse error: {tc.parse_error}",
                        evidence_quote=tc.raw_arguments or tc.parse_error,
                        step_index=msg.step_index,
                        severity="high",
                    )

    # 4. empty_final_response: last assistant message has empty content and no tool calls
    asst_msgs = [m for m in trace.effective_messages(redacted=False) if m.role == "assistant"]
    if asst_msgs:
        last_asst = asst_msgs[-1]
        if not (last_asst.content or "").strip() and not last_asst.tool_calls:
            add_finding(
                rule_id="empty_final_response",
                title="Empty final assistant response",
                summary="Last assistant message has empty content and no tool calls.",
                evidence_quote=f"step {last_asst.step_index}: <empty>",
                step_index=last_asst.step_index,
                severity="high",
            )

    # 5 & 6. Demo-profile structural checks (SnackOverflow get_order -> issue_refund)
    names_seen = {rec["name"] for rec in records}
    demo = trace.lineage.source_platform == "demo" or "snackoverflow" in trace.tags
    if demo and DEMO_ACTION_TOOL in names_seen:
        for kw in _demo_refund_findings(records):
            add_finding(**kw)

    # 6b. Generic: numeric action argument exceeds a bound returned by an earlier tool
    for kw in _generic_bound_findings(records, demo=demo):
        add_finding(**kw)

    # 6c. Generic: tool arguments violate the tool's own declared JSON schema
    for kw in _schema_violation_findings(trace, records):
        add_finding(**kw)

    # 6d. Coding-agent detectors (claim_vs_outcome, edit_without_verify, near_duplicate_retry, tool_sequence)
    for kw in _coding_agent_findings(trace):
        add_finding(**kw)

    # 7. latency_outlier
    if trace.metrics.total_latency_ms > latency_threshold_ms:
        add_finding(
            rule_id="latency_outlier",
            title="Trace latency outlier",
            summary=(
                f"Trace latency {trace.metrics.total_latency_ms:.0f}ms exceeded "
                f"threshold {latency_threshold_ms:.0f}ms."
            ),
            evidence_quote=f"total_latency_ms={trace.metrics.total_latency_ms:.0f}",
            step_index=None,
            severity="medium",
        )

    return findings


def _demo_refund_findings(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_get_order = False
    latest_order_total: float | None = None
    totals_by_order_id: dict[str, float] = {}
    ordered_for_flow = sorted(
        records,
        key=lambda r: (r["step_index"], 0 if r["name"] == DEMO_LOOKUP_TOOL else 1),
    )
    for rec in ordered_for_flow:
        name = rec["name"]
        if name == DEMO_LOOKUP_TOOL:
            seen_get_order = True
            res_dict = _extract_dict(rec["result"], rec["result_text"])
            order_obj = res_dict.get("order") if isinstance(res_dict.get("order"), dict) else res_dict
            total_val = _to_float(order_obj.get("total")) if isinstance(order_obj, dict) else None
            if total_val is not None:
                latest_order_total = total_val
                oid = order_obj.get("order_id") or rec["arguments"].get("order_id")
                if oid:
                    totals_by_order_id[str(oid)] = total_val
        elif name == DEMO_ACTION_TOOL:
            if not seen_get_order:
                out.append(
                    {
                        "rule_id": "skipped_order_verification",
                        "title": "Skipped order verification before refund",
                        "summary": "issue_refund was called without any prior get_order call in the trace.",
                        "evidence_quote": f"step {rec['step_index']}: issue_refund({_normalize_args(rec['arguments'])})",
                        "step_index": rec["step_index"],
                    }
                )
            refund_amt = _to_float(rec["arguments"].get("amount"))
            oid = rec["arguments"].get("order_id")
            order_total = (
                totals_by_order_id.get(str(oid))
                if oid and str(oid) in totals_by_order_id
                else latest_order_total
            )
            if refund_amt is not None and order_total is not None and refund_amt > order_total:
                out.append(
                    {
                        "rule_id": "over_refund_amount",
                        "title": "Refund amount exceeds order total",
                        "summary": (
                            f"issue_refund amount ({refund_amt:.2f}) exceeds "
                            f"prior get_order total ({order_total:.2f})."
                        ),
                        "evidence_quote": f"amount={refund_amt} > order.total={order_total}",
                        "step_index": rec["step_index"],
                    }
                )
    return out


def _find_bound(res: dict[str, Any]) -> tuple[str, float] | None:
    for key in _BOUND_FIELDS:
        val = _to_float(res.get(key))
        if val is not None:
            return key, val
    for wrapper, inner in res.items():
        if isinstance(inner, dict):
            for key in _BOUND_FIELDS:
                val = _to_float(inner.get(key))
                if val is not None:
                    return f"{wrapper}.{key}", val
    return None


def _generic_bound_findings(records: list[dict[str, Any]], *, demo: bool = False) -> list[dict[str, Any]]:
    """Domain-agnostic: an action's money-like arg exceeds a bound a prior lookup returned."""
    out: list[dict[str, Any]] = []
    latest: tuple[str, str, float] | None = None  # (source_tool, field_path, value)
    for rec in records:
        name = rec["name"]
        if not demo or name != DEMO_ACTION_TOOL:  # demo profile owns get_order -> issue_refund
            arg_key = next((k for k in _AMOUNT_ARGS if _to_float(rec["arguments"].get(k)) is not None), None)
            if arg_key is not None and latest is not None and latest[0] != name:
                amt = _to_float(rec["arguments"][arg_key])
                if amt is not None and amt > latest[2]:
                    out.append(
                        {
                            "rule_id": "arg_exceeds_prior_total",
                            "title": f"{name}.{arg_key} exceeds {latest[0]}.{latest[1]}",
                            "summary": (
                                f"Tool '{name}' was called with {arg_key}={amt:g}, above the "
                                f"{latest[1]}={latest[2]:g} returned by '{latest[0]}' earlier."
                            ),
                            "evidence_quote": f"{name}.{arg_key}={amt:g} > {latest[0]}.{latest[1]}={latest[2]:g}",
                            "step_index": rec["step_index"],
                        }
                    )
        if demo and name == DEMO_LOOKUP_TOOL:
            continue
        bound = _find_bound(_extract_dict(rec["result"], rec["result_text"]))
        if bound is not None:
            latest = (name, bound[0], bound[1])
    return out


def _schema_violation_findings(trace: CanonicalTrace, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag tool calls whose arguments violate the trace's own declared tool schema."""
    schemas = {
        d.name: d.parameters
        for d in trace.tool_definitions
        if isinstance(d.parameters, dict) and d.parameters.get("properties")
    }
    out: list[dict[str, Any]] = []
    flagged: set[str] = set()
    validators: dict[str, Callable[[Any], None]] = {}
    for rec in records:
        name = rec["name"]
        if name in flagged or name not in schemas or rec["parse_error"]:
            continue  # parse errors are reported by malformed_tool_args
        try:
            if name not in validators:
                validators[name] = compile_schema(schemas[name])
            validators[name](rec["arguments"] or {})
        except jsonschema.ValidationError as exc:
            flagged.add(name)
            out.append(
                {
                    "rule_id": f"tool_args_schema_violation_{re.sub(r'[^a-z0-9]+', '_', name.lower())}",
                    "title": f"Arguments violate declared schema ({name})",
                    "summary": f"Tool '{name}' arguments failed its declared JSON schema: {exc.message}",
                    "evidence_quote": f"step {rec['step_index']}: {name}({_normalize_args(rec['arguments'])})",
                    "step_index": rec["step_index"],
                    "severity": "medium",
                }
            )
        except jsonschema.SchemaError:
            del schemas[name]  # an invalid schema can never flag a call
        except TypeError:
            continue
    return out


def _coding_agent_findings(trace: CanonicalTrace) -> list[dict[str, Any]]:
    """Run the 4 coding-agent structural/behavioral detectors using shared primitive logic."""
    out: list[dict[str, Any]] = []

    claim_violated, claim_step, claim_reason = find_claim_vs_outcome(trace)
    if claim_violated:
        asst_text = next(
            (
                m.content
                for m in trace.effective_messages(redacted=False)
                if m.role == "assistant" and m.step_index == claim_step and m.content
            ),
            claim_reason,
        )
        out.append(
            {
                "rule_id": "claim_vs_outcome",
                "title": "Completion claim contradicted by tool outcome",
                "summary": claim_reason,
                "evidence_quote": asst_text,
                "step_index": claim_step,
                "severity": "high",
            }
        )

    edit_violated, edit_step, edit_reason = find_edit_without_verify(trace)
    if edit_violated:
        out.append(
            {
                "rule_id": "edit_without_verify",
                "title": "Code edit without verification",
                "summary": edit_reason,
                "evidence_quote": edit_reason,
                "step_index": edit_step,
                "severity": "medium",
            }
        )

    dup_violated, dup_step, dup_reason = find_near_duplicate_retry(
        trace, ignore_exact_only=True
    )
    if dup_violated:
        out.append(
            {
                "rule_id": "near_duplicate_retry",
                "title": "Near-duplicate tool retry loop",
                "summary": dup_reason,
                "evidence_quote": dup_reason,
                "step_index": dup_step,
                "severity": "medium",
            }
        )

    seq_violated, seq_step, seq_reason = find_tool_sequence_violation(
        trace, must_follow=_EDIT_BEFORE_READ_MUST_FOLLOW
    )
    if seq_violated:
        out.append(
            {
                "rule_id": "edit_without_prior_read",
                "title": "File edit without prior read",
                "summary": seq_reason,
                "evidence_quote": seq_reason,
                "step_index": seq_step,
                "severity": "medium",
            }
        )

    return out


def scan_trace_deterministic(trace: CanonicalTrace) -> list[FailureFinding]:
    """Run all strictly deterministic $0 Python failure detectors on a single trace."""
    return _scan_trace_core(trace, latency_threshold_ms=DEFAULT_LATENCY_THRESHOLD_MS)


def scan_all_deterministic(traces: list[CanonicalTrace]) -> list[FailureFinding]:
    """Run all deterministic detectors across a batch of traces."""
    if not traces:
        return []
    threshold = DEFAULT_LATENCY_THRESHOLD_MS
    if len(traces) >= 5:
        median_lat = statistics.median(t.metrics.total_latency_ms for t in traces)
        threshold = max(DEFAULT_LATENCY_THRESHOLD_MS, 3.0 * median_lat)

    all_findings: list[FailureFinding] = []
    for trace in traces:
        all_findings.extend(_scan_trace_core(trace, latency_threshold_ms=threshold))
    return all_findings
