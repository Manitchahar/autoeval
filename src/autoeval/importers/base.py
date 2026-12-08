"""Shared canonicalization, tool-event extraction, capability detection, and PII finalization."""

from __future__ import annotations

import json
from typing import Any

from autoeval.models import (
    CanonicalTrace,
    Message,
    ToolCall,
    ToolEvent,
    TraceCapabilities,
)
from autoeval.redaction import Redactor, redact_trace


def _parse_tool_result_content(content: str) -> tuple[Any, bool, str | None]:
    """Parse tool output content into (structured_result, is_error, error_message)."""
    stripped = content.strip()
    parsed: Any = content
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = content

    if isinstance(parsed, dict):
        if parsed.get("error"):
            return parsed, True, str(parsed["error"])
        if parsed.get("is_error") is True or str(parsed.get("status", "")).lower() == "error":
            err_msg = parsed.get("error_message") or parsed.get("message") or content
            return parsed, True, str(err_msg)
        return parsed, False, None

    low = stripped.lower()
    if (
        low.startswith(("error:", "exception:"))
        or "timeouterror" in low
        or "503 service unavailable" in low
    ):
        return parsed, True, stripped

    return parsed, False, None


def extract_tool_events(
    messages: list[Message],
    span_tool_events: list[ToolEvent] | None = None,
) -> list[ToolEvent]:
    """Extract normalized tool events from messages and optional standalone tool spans.

    Prefers the next LLM turn's `role == "tool"` messages as primary ground truth
    (`source="next_llm_message"`) and falls back to or enriches from `span_tool_events`
    (`source="tool_span"`).
    """
    span_events = list(span_tool_events or [])
    used_span_indices: set[int] = set()

    span_by_call_id: dict[str, tuple[int, ToolEvent]] = {}
    span_by_name: dict[str, list[tuple[int, ToolEvent]]] = {}
    for idx, sev in enumerate(span_events):
        if sev.tool_call_id:
            span_by_call_id.setdefault(sev.tool_call_id, (idx, sev))
        span_by_name.setdefault(sev.name, []).append((idx, sev))

    def _pop_matching_span(call_id: str | None, name: str) -> ToolEvent | None:
        if call_id and call_id in span_by_call_id:
            idx, sev = span_by_call_id[call_id]
            if idx not in used_span_indices:
                used_span_indices.add(idx)
                return sev
        for idx, sev in span_by_name.get(name, []):
            if idx not in used_span_indices:
                used_span_indices.add(idx)
                return sev
        return None

    events: list[ToolEvent] = []
    # Track pending assistant tool calls awaiting their corresponding role=="tool" message.
    pending_calls: list[tuple[int, ToolCall]] = []
    pending_by_id: dict[str, int] = {}

    # Map pending call_id -> resolved event index so we preserve call order cleanly.
    resolved_pending: dict[int, ToolEvent] = {}

    def _commit_pending_in_order() -> None:
        for pos, (step_idx, tc) in enumerate(pending_calls):
            if pos in resolved_pending:
                events.append(resolved_pending[pos])
                continue
            span_match = _pop_matching_span(tc.id, tc.name)
            if span_match is not None:
                events.append(
                    span_match.model_copy(
                        update={
                            "step_index": step_idx,
                            "tool_call_id": tc.id or span_match.tool_call_id,
                            "name": tc.name or span_match.name,
                            "arguments": tc.arguments or span_match.arguments,
                            "raw_arguments": tc.raw_arguments or span_match.raw_arguments,
                            "parse_error": tc.parse_error or span_match.parse_error,
                            "source": "tool_span",
                        }
                    )
                )
            else:
                events.append(
                    ToolEvent(
                        step_index=step_idx,
                        tool_call_id=tc.id,
                        name=tc.name,
                        arguments=tc.arguments,
                        raw_arguments=tc.raw_arguments,
                        parse_error=tc.parse_error,
                        result=None,
                        result_text="",
                        is_error=False,
                        source="inferred",
                    )
                )
        pending_calls.clear()
        pending_by_id.clear()
        resolved_pending.clear()

    for idx, msg in enumerate(messages):
        step_idx = msg.step_index if msg.step_index or idx == 0 else idx
        if msg.role == "assistant" and msg.tool_calls:
            if pending_calls:
                _commit_pending_in_order()
            for tc in msg.tool_calls:
                pos = len(pending_calls)
                pending_calls.append((step_idx, tc))
                if tc.id:
                    pending_by_id[tc.id] = pos
        elif msg.role == "tool":
            parsed_res, is_err, err_msg = _parse_tool_result_content(msg.content)
            matched_pos: int | None = None
            if msg.tool_call_id and msg.tool_call_id in pending_by_id:
                cand = pending_by_id[msg.tool_call_id]
                if cand not in resolved_pending:
                    matched_pos = cand
            if matched_pos is None:
                for pos, (_, tc) in enumerate(pending_calls):
                    if pos not in resolved_pending and (
                        not msg.tool_name or tc.name == msg.tool_name
                    ):
                        matched_pos = pos
                        break

            if matched_pos is not None:
                call_step_idx, tc = pending_calls[matched_pos]
                span_match = _pop_matching_span(tc.id, tc.name)
                resolved_pending[matched_pos] = ToolEvent(
                    step_index=call_step_idx,
                    tool_call_id=tc.id or msg.tool_call_id,
                    name=tc.name or msg.tool_name or "unknown_tool",
                    arguments=tc.arguments,
                    raw_arguments=tc.raw_arguments or (span_match.raw_arguments if span_match else None),
                    parse_error=tc.parse_error or (span_match.parse_error if span_match else None),
                    result=parsed_res,
                    result_text=msg.content,
                    is_error=is_err,
                    error_message=err_msg,
                    latency_ms=span_match.latency_ms if span_match else None,
                    source="next_llm_message",
                )
            else:
                # Standalone tool message without preceding assistant tool_calls
                tool_name = msg.tool_name or "unknown_tool"
                span_match = _pop_matching_span(msg.tool_call_id, tool_name)
                events.append(
                    ToolEvent(
                        step_index=step_idx,
                        tool_call_id=msg.tool_call_id,
                        name=tool_name,
                        arguments=span_match.arguments if span_match else {},
                        raw_arguments=span_match.raw_arguments if span_match else None,
                        result=parsed_res,
                        result_text=msg.content,
                        is_error=is_err,
                        error_message=err_msg,
                        latency_ms=span_match.latency_ms if span_match else None,
                        source="next_llm_message",
                    )
                )
        else:
            if pending_calls:
                _commit_pending_in_order()

    if pending_calls:
        _commit_pending_in_order()

    # Append any remaining standalone tool spans that weren't matched to messages.
    for idx, sev in enumerate(span_events):
        if idx not in used_span_indices:
            events.append(sev.model_copy(update={"source": "tool_span"}))

    return events


def detect_capabilities(trace: CanonicalTrace) -> TraceCapabilities:
    """Inspect a canonical trace and report what downstream capabilities are supported."""
    has_tool_definitions = len(trace.tool_definitions) > 0
    has_tool_results = any(m.role == "tool" for m in trace.messages) or any(
        ev.result is not None or bool(ev.result_text) or ev.is_error
        for ev in trace.tool_events
    )
    has_system_prompt = bool(trace.system_prompt.strip()) or any(
        m.role == "system" and bool(m.content.strip()) for m in trace.messages
    )

    seen_user_or_tool = False
    has_assistant_after_user_or_tool = False
    for m in trace.messages:
        if m.role in ("user", "tool"):
            seen_user_or_tool = True
        elif m.role == "assistant" and seen_user_or_tool:
            has_assistant_after_user_or_tool = True
            break

    can_replay_step = has_tool_definitions and has_assistant_after_user_or_tool

    notes: list[str] = []
    if not has_tool_definitions:
        notes.append("Missing tool_definitions: step replay disabled (eval-only mode).")
    elif not has_assistant_after_user_or_tool:
        notes.append("No assistant step after user/tool message: step replay disabled.")
    if not has_system_prompt:
        notes.append("No system prompt recorded.")
    if not has_tool_results and any(m.tool_calls for m in trace.messages):
        notes.append("Assistant made tool calls without recorded tool outputs.")

    return TraceCapabilities(
        has_tool_definitions=has_tool_definitions,
        has_tool_results=has_tool_results,
        has_system_prompt=has_system_prompt,
        can_replay_step=can_replay_step,
        notes=notes,
    )


def finalize_trace(
    trace: CanonicalTrace,
    redactor: Redactor | None = None,
) -> CanonicalTrace:
    """Normalize step indices, extract tool events if missing, detect capabilities, and redact PII."""
    normalized_messages: list[Message] = []
    needs_reindex = len(trace.messages) > 1 and all(
        m.step_index == 0 for m in trace.messages
    )
    for idx, msg in enumerate(trace.messages):
        if needs_reindex:
            normalized_messages.append(msg.model_copy(update={"step_index": idx}))
        else:
            normalized_messages.append(msg)

    system_prompt = trace.system_prompt
    if not system_prompt:
        for msg in normalized_messages:
            if msg.role == "system" and msg.content.strip():
                system_prompt = msg.content
                break

    tool_events = trace.tool_events
    if not tool_events:
        tool_events = extract_tool_events(normalized_messages)

    updated = trace.model_copy(
        update={
            "system_prompt": system_prompt,
            "messages": normalized_messages,
            "tool_events": tool_events,
        }
    )
    capabilities = detect_capabilities(updated)
    updated = updated.model_copy(update={"capabilities": capabilities})
    return redact_trace(updated, redactor=redactor)
