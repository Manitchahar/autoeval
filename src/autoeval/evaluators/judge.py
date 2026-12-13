"""Binary LLM-as-a-Judge evaluator operating strictly on redacted traces."""

from __future__ import annotations

import json
import re
from typing import Any

from autoeval.llm import LLMClient
from autoeval.models import CanonicalTrace, CheckSpec, CheckVerdict
from autoeval.redaction import redact_trace, redacted_system_prompt


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def format_trace_for_judge(trace: CanonicalTrace) -> str:
    """Render redacted messages and tool events into a clean transcript for LLM judging."""
    needs_redaction = (bool(trace.messages) and not trace.redacted_messages) or (
        bool(trace.tool_events) and not trace.redacted_tool_events
    )
    safe = redact_trace(trace) if needs_redaction else trace
    lines: list[str] = [f"TRACE_ID: {safe.trace_id}"]
    if safe.system_prompt:
        lines.append(f"[system]: {redacted_system_prompt(safe)}")

    for msg in safe.effective_messages(redacted=True):
        lines.append(f"[step {msg.step_index}] {msg.role.upper()}: {msg.content}")
        for tc in msg.tool_calls:
            args_str = json.dumps(tc.arguments, ensure_ascii=False)
            lines.append(f"  tool_call: {tc.name}({args_str})")
            if tc.parse_error:
                lines.append(f"  tool_parse_error: {tc.parse_error}")

    for ev in safe.effective_tool_events(redacted=True):
        args_str = json.dumps(ev.arguments, ensure_ascii=False)
        status = "ERROR" if ev.is_error else "OK"
        res_str = ev.result_text or (
            json.dumps(ev.result, ensure_ascii=False) if ev.result is not None else ""
        )
        lines.append(
            f"  tool_event [step {ev.step_index}] {ev.name}({args_str}) -> [{status}] {res_str}"
        )

    return "\n".join(lines)


def evaluate_llm_judge(
    check: CheckSpec,
    trace: CanonicalTrace,
    llm_client: LLMClient,
) -> CheckVerdict:
    """Run a strictly binary pass/fail LLM judge using the check's rubric and examples."""
    transcript = format_trace_for_judge(trace)

    examples_block = ""
    if check.examples:
        rendered_examples: list[str] = []
        for idx, ex in enumerate(check.examples[:4], start=1):
            label = str(ex.get("label", "example")).upper()
            excerpt = str(ex.get("excerpt", ""))
            rendered_examples.append(f"Example {idx} ({label}):\n{excerpt}")
        examples_block = "\n\nFEW-SHOT EXAMPLES:\n" + "\n---\n".join(rendered_examples)

    system_prompt = (
        "You are a strict binary AI evaluation judge. "
        "Evaluate the redacted trace ONLY against the provided rubric and examples. "
        'Respond strictly in JSON: {"passed": true | false, "reason": "<brief justification>", "step_index": <int or null>}.'
    )
    user_prompt = (
        f"CHECK: {check.name}\n"
        f"DESCRIPTION: {check.description}\n\n"
        f"RUBRIC:\n{check.rubric or check.description}"
        f"{examples_block}\n\n"
        f"TRACE TO EVALUATE:\n{transcript}"
    )

    resp = llm_client.chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        response_json=True,
    )

    parsed: dict[str, Any] = {}
    try:
        raw = json.loads(_strip_json_fences(resp.content))
        if isinstance(raw, dict):
            parsed = raw
    except (ValueError, TypeError):
        parsed = {}

    raw_passed = parsed.get("passed")
    if isinstance(raw_passed, bool):
        passed = raw_passed
    elif isinstance(raw_passed, str) and raw_passed.strip().lower() in ("true", "false"):
        passed = raw_passed.strip().lower() == "true"
    else:
        raise ValueError("Judge returned no valid boolean verdict. Retry before scoring.")
    reason = str(parsed.get("reason") or resp.content[:200] or "Judge returned no reason.")
    step_index = parsed.get("step_index")
    if isinstance(step_index, bool) or not isinstance(step_index, int):
        step_index = None

    return CheckVerdict(
        trace_id=trace.trace_id,
        check_id=check.id,
        passed=passed,
        reason=reason,
        step_index=step_index,
        score_type="llm_judge",
        cost_usd=float(resp.cost_usd or 0.0),
        latency_ms=float(resp.latency_ms or 0.0),
        rubric_version=check.calibration.rubric_version,
    )
