"""Flexible JSONL importer supporting native CanonicalTrace, OpenAI chat, and HF tool-calling formats."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_HERMES_TOOL_CALL_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE)
_HERMES_TOOL_RESP_RE = re.compile(r"<tool_response>\s*([\s\S]*?)\s*</tool_response>", re.IGNORECASE)

from pydantic import ValidationError

from autoeval.importers.base import finalize_trace
from autoeval.models import (
    CanonicalTrace,
    ImportCapabilityReport,
    Message,
    ToolCall,
    ToolDefinition,
    TraceLineage,
    TraceMetrics,
    utc_now,
)
from autoeval.redaction import Redactor
from autoeval.store import AutoEvalStore


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=UTC)
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            return utc_now()
    return utc_now()


def _coerce_content(raw_content: Any) -> str:
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(str(item["content"]))
                else:
                    parts.append(json.dumps(item))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(raw_content, dict):
        return json.dumps(raw_content)
    return str(raw_content)


def _parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any], str | None, str | None]:
    if raw_args is None:
        return {}, None, None
    if isinstance(raw_args, dict):
        return raw_args, json.dumps(raw_args), None
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}, raw_args, None
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed, raw_args, None
            return {"value": parsed}, raw_args, None
        except json.JSONDecodeError as exc:
            return {}, raw_args, f"JSONDecodeError: {exc}"
    return {"value": raw_args}, json.dumps(raw_args), None


def _parse_tool_definitions(raw_tools: Any) -> list[ToolDefinition]:
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except json.JSONDecodeError:
            return []
    if not isinstance(raw_tools, list):
        return []

    defs: list[ToolDefinition] = []
    for item in raw_tools:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except json.JSONDecodeError:
                continue
        if not isinstance(item, dict):
            continue
        if "function" in item and isinstance(item["function"], dict):
            fn = item["function"]
        else:
            fn = item
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        params = fn.get("parameters") or fn.get("input_schema") or {}
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError:
                params = {}
        if not isinstance(params, dict):
            params = {}
        defs.append(
            ToolDefinition(
                name=name,
                description=str(fn.get("description") or ""),
                parameters=params,
            )
        )
    return defs


def _parse_tool_calls(raw_calls: Any, step_idx: int) -> list[ToolCall]:
    if not isinstance(raw_calls, list):
        return []
    calls: list[ToolCall] = []
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or tc.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments")
        args, raw_str, parse_err = _parse_tool_arguments(raw_args)
        call_id = str(tc.get("id") or f"call_{step_idx}_{idx + 1}")
        calls.append(
            ToolCall(
                id=call_id,
                name=name,
                arguments=args,
                raw_arguments=raw_str,
                parse_error=parse_err,
            )
        )
    return calls


def _normalize_role(raw_role: str) -> str:
    r = raw_role.strip().lower()
    if r in ("system",):
        return "system"
    if r in ("user", "human"):
        return "user"
    if r in ("assistant", "gpt", "model", "bot", "ai"):
        return "assistant"
    if r in ("tool", "function", "observation", "function_response"):
        return "tool"
    return "user"


def _parse_openai_messages(raw_messages: list[Any]) -> list[Message]:
    messages: list[Message] = []
    for idx, item in enumerate(raw_messages):
        if not isinstance(item, dict):
            continue
        role = _normalize_role(str(item.get("role") or "user"))
        content = _coerce_content(item.get("content"))
        tool_calls = _parse_tool_calls(item.get("tool_calls"), idx)
        if not tool_calls and isinstance(item.get("function_call"), dict):
            fc = item["function_call"]
            args, raw_str, parse_err = _parse_tool_arguments(fc.get("arguments"))
            tool_calls = [
                ToolCall(
                    id=f"call_{idx}_1",
                    name=str(fc.get("name") or ""),
                    arguments=args,
                    raw_arguments=raw_str,
                    parse_error=parse_err,
                )
            ]
        messages.append(
            Message(
                step_index=int(item.get("step_index", idx)),
                role=role,  # type: ignore[arg-type]
                content=content,
                tool_calls=tool_calls,
                tool_call_id=item.get("tool_call_id"),
                tool_name=item.get("name") or item.get("tool_name"),
                timestamp=_parse_timestamp(item["timestamp"]) if item.get("timestamp") else None,
                span_id=item.get("span_id"),
            )
        )
    return messages


def _parse_hf_conversations(raw: dict[str, Any]) -> list[Message]:
    messages: list[Message] = []
    sys_text = _coerce_content(raw.get("system"))
    if sys_text:
        messages.append(Message(step_index=0, role="system", content=sys_text))

    conv = raw.get("conversations") or []
    call_seq = 0
    last_call_id: str | None = None
    last_call_name: str | None = None
    pending_calls: list[tuple[str, str]] = []

    def _pop_pending_call(name_hint: str | None = None) -> tuple[str | None, str | None]:
        if name_hint:
            for idx, (cid, cname) in enumerate(pending_calls):
                if cname == name_hint:
                    pending_calls.pop(idx)
                    return cid, cname
        if pending_calls:
            return pending_calls.pop(0)
        return last_call_id, last_call_name

    for item in conv:
        if not isinstance(item, dict):
            continue
        raw_role = str(item.get("from") or item.get("role") or "user").strip().lower()
        val = item.get("value") if "value" in item else item.get("content")
        step_idx = len(messages)

        if raw_role in ("function_call", "tool_call"):
            call_seq += 1
            text_val = _coerce_content(val)
            parsed_call: Any = None
            try:
                parsed_call = json.loads(text_val)
            except json.JSONDecodeError:
                parsed_call = None

            if isinstance(parsed_call, dict) and parsed_call.get("name"):
                args, raw_str, parse_err = _parse_tool_arguments(parsed_call.get("arguments"))
                cid = str(parsed_call.get("id") or f"call_hf_{call_seq}")
                name = str(parsed_call["name"])
                last_call_id, last_call_name = cid, name
                pending_calls.append((cid, name))
                messages.append(
                    Message(
                        step_index=step_idx,
                        role="assistant",
                        content="",
                        tool_calls=[
                            ToolCall(
                                id=cid,
                                name=name,
                                arguments=args,
                                raw_arguments=raw_str,
                                parse_error=parse_err,
                            )
                        ],
                    )
                )
            else:
                messages.append(Message(step_index=step_idx, role="assistant", content=text_val))
        elif raw_role in ("observation", "tool", "function_response", "function"):
            text_val = _coerce_content(val)
            explicit_name = item.get("name") or item.get("tool_name")
            resp_matches = _HERMES_TOOL_RESP_RE.findall(text_val)
            if resp_matches:
                for rm in resp_matches:
                    r_name: str | None = str(explicit_name) if explicit_name else None
                    r_content = rm
                    try:
                        parsed_resp = json.loads(rm)
                        if isinstance(parsed_resp, dict):
                            if parsed_resp.get("name"):
                                r_name = str(parsed_resp["name"])
                            if "content" in parsed_resp:
                                c = parsed_resp["content"]
                                r_content = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                    except json.JSONDecodeError:
                        pass
                    matched_id, matched_name = _pop_pending_call(r_name)
                    messages.append(
                        Message(
                            step_index=len(messages),
                            role="tool",
                            content=r_content,
                            tool_call_id=item.get("tool_call_id") or matched_id,
                            tool_name=r_name or matched_name or None,
                        )
                    )
            else:
                matched_id, matched_name = _pop_pending_call(str(explicit_name) if explicit_name else None)
                messages.append(
                    Message(
                        step_index=step_idx,
                        role="tool",
                        content=text_val,
                        tool_call_id=item.get("tool_call_id") or matched_id,
                        tool_name=explicit_name or matched_name,
                    )
                )
        else:
            role = _normalize_role(raw_role)
            text_val = _coerce_content(val)
            tool_calls = _parse_tool_calls(item.get("tool_calls"), step_idx)
            if role == "assistant" and not tool_calls:
                xml_calls = _HERMES_TOOL_CALL_RE.findall(text_val)
                if xml_calls:
                    for raw_xml in xml_calls:
                        call_seq += 1
                        try:
                            parsed_xml = json.loads(raw_xml)
                        except json.JSONDecodeError:
                            parsed_xml = None
                        if isinstance(parsed_xml, dict) and parsed_xml.get("name"):
                            args, raw_str, parse_err = _parse_tool_arguments(parsed_xml.get("arguments"))
                            cid = str(parsed_xml.get("id") or f"call_hermes_{call_seq}")
                            tool_calls.append(
                                ToolCall(
                                    id=cid,
                                    name=str(parsed_xml["name"]),
                                    arguments=args,
                                    raw_arguments=raw_str,
                                    parse_error=parse_err,
                                )
                            )
                    text_val = _HERMES_TOOL_CALL_RE.sub("", text_val).strip()
            if tool_calls:
                last_call_id = tool_calls[-1].id
                last_call_name = tool_calls[-1].name
                for tc in tool_calls:
                    pending_calls.append((tc.id, tc.name))
            messages.append(
                Message(
                    step_index=step_idx,
                    role=role,  # type: ignore[arg-type]
                    content=text_val,
                    tool_calls=tool_calls,
                )
            )
    return messages


def _parse_hf_query_answers(raw: dict[str, Any]) -> list[Message]:
    messages: list[Message] = []
    if raw.get("system"):
        messages.append(Message(step_index=0, role="system", content=_coerce_content(raw["system"])))

    messages.append(
        Message(step_index=len(messages), role="user", content=_coerce_content(raw.get("query")))
    )

    answers = raw.get("answers")
    if isinstance(answers, str):
        try:
            answers = json.loads(answers)
        except json.JSONDecodeError:
            pass

    if isinstance(answers, list):
        tool_calls: list[ToolCall] = []
        for idx, ans in enumerate(answers):
            if isinstance(ans, dict) and ans.get("name"):
                args, raw_str, parse_err = _parse_tool_arguments(ans.get("arguments"))
                tool_calls.append(
                    ToolCall(
                        id=str(ans.get("id") or f"call_xlam_{idx + 1}"),
                        name=str(ans["name"]),
                        arguments=args,
                        raw_arguments=raw_str,
                        parse_error=parse_err,
                    )
                )
        if tool_calls:
            messages.append(
                Message(step_index=len(messages), role="assistant", content="", tool_calls=tool_calls)
            )
        else:
            messages.append(
                Message(step_index=len(messages), role="assistant", content=_coerce_content(answers))
            )
    else:
        messages.append(
            Message(step_index=len(messages), role="assistant", content=_coerce_content(answers))
        )

    if raw.get("final_answer"):
        messages.append(
            Message(
                step_index=len(messages),
                role="assistant",
                content=_coerce_content(raw["final_answer"]),
            )
        )
    return messages


def _extract_metrics(raw: dict[str, Any]) -> TraceMetrics:
    if isinstance(raw.get("metrics"), dict):
        try:
            return TraceMetrics.model_validate(raw["metrics"])
        except ValidationError:
            return TraceMetrics()
    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
    return TraceMetrics(
        total_latency_ms=float(raw.get("latency_ms") or 0.0),
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
        cost_usd=float(raw.get("cost_usd") or 0.0),
        model=raw.get("model"),
    )


def _stable_trace_id(line_num: int, raw: dict[str, Any], source_label: str) -> str:
    candidate = raw.get("trace_id") or raw.get("id")
    if candidate:
        return str(candidate)
    digest = hashlib.sha256(
        f"{source_label}:{line_num}:{json.dumps(raw, sort_keys=True)}".encode()
    ).hexdigest()[:16]
    return f"{source_label}-{digest}"


def parse_trace_record(
    raw: dict[str, Any],
    line_num: int,
    *,
    source_label: str = "jsonl",
    redactor: Redactor | None = None,
) -> CanonicalTrace:
    """Convert a single JSONL dict (native, OpenAI chat, or HF tool-calling) into a CanonicalTrace."""
    platform = source_label if source_label in ("langfuse", "jsonl", "demo", "otel") else "jsonl"

    # (a) Native CanonicalTrace dict
    if "lineage" in raw and "trace_id" in raw and "messages" in raw:
        trace = CanonicalTrace.model_validate(raw)
        return finalize_trace(trace, redactor=redactor)

    trace_id = _stable_trace_id(line_num, raw, source_label)
    session_id = raw.get("session_id") or raw.get("conversation_id")
    if session_id is not None:
        session_id = str(session_id)

    tool_defs = _parse_tool_definitions(
        raw.get("tools") if "tools" in raw else raw.get("tool_definitions") or raw.get("functions")
    )

    # (b) OpenAI chat-style JSONL & (c) HF messages+tools
    if isinstance(raw.get("messages"), list):
        messages = _parse_openai_messages(raw["messages"])
    # (c1) HF conversations (ShareGPT / Glaive / Hermes)
    elif isinstance(raw.get("conversations"), list):
        messages = _parse_hf_conversations(raw)
    # (c2) HF query + answers (xLAM / ToolBench)
    elif "query" in raw and "answers" in raw:
        messages = _parse_hf_query_answers(raw)
    # (c3) Simple prompt/response fallback
    else:
        prompt_text = _coerce_content(raw.get("prompt") or raw.get("instruction") or raw.get("input"))
        resp_text = _coerce_content(raw.get("response") or raw.get("output") or raw.get("completion"))
        messages = []
        if raw.get("system"):
            messages.append(Message(step_index=0, role="system", content=_coerce_content(raw["system"])))
        if prompt_text:
            messages.append(Message(step_index=len(messages), role="user", content=prompt_text))
        if resp_text:
            messages.append(Message(step_index=len(messages), role="assistant", content=resp_text))

    system_prompt = _coerce_content(raw.get("system_prompt") or raw.get("system") or "")
    created_at = _parse_timestamp(raw.get("created_at") or raw.get("timestamp"))
    tags = [str(t) for t in (raw.get("tags") or [])]
    metadata = dict(raw.get("metadata") or {})

    trace = CanonicalTrace(
        trace_id=trace_id,
        session_id=session_id,
        created_at=created_at,
        lineage=TraceLineage(
            source_platform=platform,  # type: ignore[arg-type]
            external_trace_id=str(raw.get("id") or raw.get("trace_id") or trace_id),
            external_session_id=session_id,
        ),
        system_prompt=system_prompt,
        messages=messages,
        tool_definitions=tool_defs,
        metrics=_extract_metrics(raw),
        tags=tags,
        metadata=metadata,
    )
    return finalize_trace(trace, redactor=redactor)


def import_jsonl(
    path: Path,
    store: AutoEvalStore,
    redactor: Redactor | None = None,
    source_label: str = "jsonl",
) -> ImportCapabilityReport:
    """Import traces from a JSONL file into local SQLite store and return capability report."""
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()

    records: list[tuple[int, dict[str, Any]]] = []
    if stripped.startswith("["):
        loaded = json.loads(stripped)
        if isinstance(loaded, list):
            for idx, item in enumerate(loaded, start=1):
                if isinstance(item, dict):
                    records.append((idx, item))
    else:
        for line_num, line in enumerate(text.splitlines(), start=1):
            line_s = line.strip()
            if not line_s:
                continue
            item = json.loads(line_s)
            if isinstance(item, dict):
                records.append((line_num, item))

    seen_ids: set[str] = set()
    unique_traces: list[CanonicalTrace] = []
    in_file_dups = 0

    for line_num, raw in records:
        trace = parse_trace_record(raw, line_num, source_label=source_label, redactor=redactor)
        if trace.trace_id in seen_ids:
            in_file_dups += 1
            continue
        seen_ids.add(trace.trace_id)
        unique_traces.append(trace)

    inserted_new, updated_existing = store.upsert_traces(unique_traces)

    session_ids = {t.session_id for t in unique_traces if t.session_id}
    pii_total = sum(t.pii_redacted_count for t in unique_traces)
    replay_capable = sum(1 for t in unique_traces if t.capabilities.can_replay_step)
    eval_only = len(unique_traces) - replay_capable

    warnings: list[str] = []
    if eval_only > 0:
        warnings.append(
            f"{eval_only} trace(s) lack tool_definitions or replayable assistant steps "
            "(eval-only mode; skipped in replay --step)."
        )

    return ImportCapabilityReport(
        source=source_label,
        imported_count=inserted_new,
        skipped_duplicate_count=updated_existing + in_file_dups,
        session_count=len(session_ids),
        pii_fields_redacted=pii_total,
        replay_capable_count=replay_capable,
        eval_only_count=eval_only,
        warnings=warnings,
    )
