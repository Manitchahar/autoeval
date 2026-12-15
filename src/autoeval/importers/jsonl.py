"""Flexible JSONL importer supporting native CanonicalTrace, OpenAI chat, and HF tool-calling formats."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_HERMES_OPEN_RE: dict[str, re.Pattern[str]] = {
    "tool_call": re.compile(r"<tool_call>", re.IGNORECASE),
    "tool_response": re.compile(r"<tool_response>", re.IGNORECASE),
}
_HERMES_CLOSE_RE: dict[str, re.Pattern[str]] = {
    "tool_call": re.compile(r"</tool_call>", re.IGNORECASE),
    "tool_response": re.compile(r"</tool_response>", re.IGNORECASE),
}
_JSON_DECODER = json.JSONDecoder()


def _extract_hermes_blocks(text: str, tag_name: str) -> list[tuple[int, int, str]]:
    """Extract (start, end, body) spans for `<tag_name>...</tag_name>`.

    Decodes leading JSON payloads with `raw_decode` so literal closing tags inside
    JSON string values do not truncate the block.
    """
    open_re = _HERMES_OPEN_RE[tag_name]
    close_re = _HERMES_CLOSE_RE[tag_name]
    blocks: list[tuple[int, int, str]] = []
    pos = 0
    while True:
        open_m = open_re.search(text, pos)
        if not open_m:
            break
        body_start = open_m.end()
        ws = body_start
        while ws < len(text) and text[ws].isspace():
            ws += 1
        if ws < len(text) and text[ws] in "{[":
            try:
                _, json_end = _JSON_DECODER.raw_decode(text, ws)
            except json.JSONDecodeError:
                json_end = -1
            if json_end != -1:
                after_ws = json_end
                while after_ws < len(text) and text[after_ws].isspace():
                    after_ws += 1
                close_m = close_re.match(text, after_ws)
                if close_m:
                    blocks.append((open_m.start(), close_m.end(), text[ws:json_end]))
                    pos = close_m.end()
                    continue
        close_m = close_re.search(text, body_start)
        if not close_m:
            break
        blocks.append((open_m.start(), close_m.end(), text[body_start:close_m.start()].strip()))
        pos = close_m.end()
    return blocks


def _strip_spans(text: str, spans: list[tuple[int, int]]) -> str:
    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        if start > cursor:
            parts.append(text[cursor:start])
        cursor = end
    if cursor < len(text):
        parts.append(text[cursor:])
    return "".join(parts).strip()


def _unique_call_id(base_id: str, used_ids: set[str]) -> str:
    candidate = base_id
    suffix = 2
    while candidate in used_ids:
        candidate = f"{base_id}#{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate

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


def _safe_float(value: Any) -> float:
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        result = float(value)
        return result if math.isfinite(result) else 0.0
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _safe_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _coerce_id(value: Any) -> str | None:
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        s = str(value).strip()
        return s or None
    return None


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(float(value) / 1000 if abs(value) >= 1e12 else float(value), tz=UTC)
        except (OverflowError, OSError, ValueError):
            return utc_now()
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        try:  # epoch seconds/millis exported as a string
            num = float(raw)
        except ValueError:
            num = None
        if num is not None and abs(num) >= 1e8:
            # Heuristic: plain numeric strings are epoch timestamps, not ISO dates.
            try:
                return datetime.fromtimestamp(num / 1000 if abs(num) >= 1e12 else num, tz=UTC)
            except (OverflowError, OSError, ValueError):
                return utc_now()
        if raw.endswith(("Z", "z")):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            return utc_now()
    return utc_now()


_MEDIA_BLOCK_TYPES = {
    "image", "input_image", "image_url", "audio", "input_audio", "file", "input_file", "video",
}


def _coerce_content(raw_content: Any) -> str:
    """Flatten str/list/dict content blocks (OpenAI + Anthropic styles) to text.

    Media blocks become a short placeholder instead of dumping base64/URLs into
    the transcript. ``tool_use`` blocks are handled by the message parser; if one
    reaches here it is rendered compactly so the call is still visible.
    """
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if item is None:
                continue
            text = _coerce_content(item)
            if text:
                parts.append(text)
        return "\n".join(parts)
    if isinstance(raw_content, dict):
        btype = str(raw_content.get("type") or "")
        if btype in _MEDIA_BLOCK_TYPES:
            return f"[{btype}]"
        if btype == "tool_result":
            inner = raw_content.get("content")
            text = _coerce_content(inner) if inner is not None else ""
            if raw_content.get("is_error"):
                return f"Error: {text}" if text else "Error: tool_result"
            return text
        if btype == "tool_use":
            return json.dumps(raw_content, ensure_ascii=False, default=str)
        for key in ("text", "refusal", "output_text", "input_text"):
            if raw_content.get(key) is not None:
                return _coerce_content(raw_content[key])
        if "content" in raw_content:
            return _coerce_content(raw_content["content"])
        if "value" in raw_content and btype:
            return _coerce_content(raw_content["value"])
        if "message" in raw_content and isinstance(raw_content["message"], str):
            return raw_content["message"]
        return json.dumps(raw_content, ensure_ascii=False, default=str)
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
    if isinstance(raw_tools, dict):
        # Single tool object, or a {name: schema} mapping (some exporters).
        if isinstance(raw_tools.get("name"), str) or "function" in raw_tools:
            raw_tools = [raw_tools]
        else:
            raw_tools = [
                {"name": k, **(v if isinstance(v, dict) else {"parameters": v})}
                for k, v in raw_tools.items()
            ]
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
    if isinstance(raw_calls, dict):
        raw_calls = [raw_calls]
    if isinstance(raw_calls, str):
        if not raw_calls.strip():
            return []
        try:
            parsed = json.loads(raw_calls)
            raw_calls = parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:
            # A bare string call (lost structure) is still a call: keep it visible.
            return [ToolCall(
                id=f"call_{step_idx}_1", name="unknown_tool", arguments={},
                raw_arguments=raw_calls,
                parse_error=f"tool_call is not structured JSON: {raw_calls[:120]}",
            )]
    if not isinstance(raw_calls, list):
        return []
    calls: list[ToolCall] = []
    used_ids: set[str] = set()
    for idx, tc in enumerate(raw_calls):
        if isinstance(tc, str):
            try:
                tc = json.loads(tc)
            except json.JSONDecodeError:
                calls.append(ToolCall(
                    id=_unique_call_id(f"call_{step_idx}_{idx + 1}", used_ids),
                    name="unknown_tool", arguments={},
                    raw_arguments=tc,
                    parse_error=f"tool_call is not structured JSON: {tc[:120]}",
                ))
                continue
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or tc.get("name") or "").strip()
        if "arguments" in fn:
            raw_args = fn.get("arguments")
        elif "arguments" in tc:
            raw_args = tc.get("arguments")
        elif "input" in fn:  # Anthropic tool_use / OpenAI custom tools
            raw_args = fn.get("input")
        else:
            raw_args = tc.get("input")
        args, raw_str, parse_err = _parse_tool_arguments(raw_args)
        if not name:
            # Never silently drop a call: downstream failure checks must see it.
            name = "unknown_tool"
            parse_err = (parse_err + "; " if parse_err else "") + "tool_call missing name"
        base_id = _coerce_id(tc.get("call_id") or tc.get("id") or tc.get("tool_call_id")) or f"call_{step_idx}_{idx + 1}"
        # Duplicate ids in one parallel-call block would corrupt id-based pairing.
        call_id = _unique_call_id(base_id, used_ids)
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
    if r in ("system", "developer"):
        return "system"
    if r in ("user", "human"):
        return "user"
    if r in ("assistant", "gpt", "model", "bot", "ai"):
        return "assistant"
    if r in ("tool", "function", "observation", "function_response"):
        return "tool"
    return "user"


def _split_content_blocks(raw_content: Any) -> tuple[str, list[ToolCall], list[dict[str, Any]]]:
    """Return (text, tool_use calls, tool_result blocks) from a content value."""
    if not isinstance(raw_content, list):
        return _coerce_content(raw_content), [], []
    text_parts: list[str] = []
    calls: list[ToolCall] = []
    results: list[dict[str, Any]] = []
    for block in raw_content:
        if isinstance(block, dict) and block.get("type") == "tool_use":
            name = str(block.get("name") or "").strip() or "unknown_tool"
            raw_args = block.get("input") if "input" in block else block.get("arguments")
            args, raw_str, parse_err = _parse_tool_arguments(raw_args)
            if not str(block.get("name") or "").strip():
                parse_err = (parse_err + "; " if parse_err else "") + "tool_call missing name"
            calls.append(ToolCall(
                id=_coerce_id(block.get("id")) or f"call_block_{len(calls) + 1}",
                name=name, arguments=args, raw_arguments=raw_str, parse_error=parse_err,
            ))
        elif isinstance(block, dict) and block.get("type") == "tool_result":
            results.append(block)
        else:
            t = _coerce_content(block)
            if t:
                text_parts.append(t)
    return "\n".join(text_parts), calls, results


def _parse_openai_messages(raw_messages: list[Any]) -> list[Message]:
    messages: list[Message] = []

    def _add(msg: Message) -> None:
        msg.step_index = len(messages)  # positional order is ground truth
        messages.append(msg)

    for item in raw_messages:
        if isinstance(item, str):
            if item.strip():
                _add(Message(role="user", content=item))
            continue
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type") or "")
        # OpenAI Responses-API items used as message entries.
        if itype in ("function_call", "custom_tool_call") and "role" not in item:
            raw_args = item.get("arguments") if "arguments" in item else item.get("input")
            args, raw_str, parse_err = _parse_tool_arguments(raw_args)
            name = str(item.get("name") or "").strip()
            if not name:
                name = "unknown_tool"
                parse_err = (parse_err + "; " if parse_err else "") + "tool_call missing name"
            _add(Message(
                role="assistant", content=_coerce_content(item.get("content")),
                tool_calls=[ToolCall(
                    id=_coerce_id(item.get("call_id") or item.get("id")) or f"call_{len(messages)}_1",
                    name=name, arguments=args, raw_arguments=raw_str, parse_error=parse_err,
                )],
            ))
            continue
        if itype in ("function_call_output", "custom_tool_call_output") and "role" not in item:
            _add(Message(
                role="tool",
                content=_coerce_content(item.get("output") if "output" in item else item.get("content")),
                tool_call_id=_coerce_id(item.get("call_id") or item.get("id")),
                tool_name=_coerce_id(item.get("name")),
            ))
            continue

        if not item.get("role") and _coerce_id(item.get("tool_call_id")):
            role = "tool"
        else:
            role = _normalize_role(str(item.get("role") or "user"))
        text, block_calls, tool_results = _split_content_blocks(item.get("content"))
        tool_calls = _parse_tool_calls(item.get("tool_calls"), len(messages))
        used_ids = {c.id for c in tool_calls}
        for bc in block_calls:  # keep ids unique across both sources
            if bc.id in used_ids:
                bc = bc.model_copy(update={"id": _unique_call_id(f"{bc.id}#b", used_ids)})
            else:
                used_ids.add(bc.id)
            tool_calls.append(bc)
        if not tool_calls and isinstance(item.get("function_call"), dict):
            fc = item["function_call"]
            args, raw_str, parse_err = _parse_tool_arguments(fc.get("arguments"))
            name = str(fc.get("name") or "").strip()
            if not name:
                name = "unknown_tool"
                parse_err = (parse_err + "; " if parse_err else "") + "tool_call missing name"
            tool_calls = [ToolCall(
                id=f"call_{len(messages)}_1", name=name, arguments=args,
                raw_arguments=raw_str, parse_error=parse_err,
            )]

        ts = _parse_timestamp(item["timestamp"]) if item.get("timestamp") else None
        span_id = _coerce_id(item.get("span_id"))

        if tool_results:
            # Anthropic-style: tool results ride in a user turn. Emit one tool
            # message per result so each pairs with its call by id.
            for tr in tool_results:
                _add(Message(
                    role="tool", content=_coerce_content(tr), timestamp=ts, span_id=span_id,
                    tool_call_id=_coerce_id(tr.get("tool_use_id") or tr.get("tool_call_id") or tr.get("id")),
                    tool_name=_coerce_id(tr.get("name")),
                ))
            if text.strip() or role != "user":
                _add(Message(
                    role=role, content=text, tool_calls=tool_calls, timestamp=ts, span_id=span_id,
                    tool_call_id=_coerce_id(item.get("tool_call_id")),
                    tool_name=_coerce_id(item.get("name") or item.get("tool_name")),
                ))
            continue

        _add(Message(
            role=role,  # type: ignore[arg-type]
            content=text,
            tool_calls=tool_calls,
            tool_call_id=_coerce_id(item.get("tool_call_id")),
            tool_name=_coerce_id(item.get("name") or item.get("tool_name")),
            timestamp=ts,
            span_id=span_id,
        ))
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
                cid = _coerce_id(parsed_call.get("id")) or f"call_hf_{call_seq}"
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
            explicit_name = _coerce_id(item.get("name") or item.get("tool_name"))
            explicit_call_id = _coerce_id(item.get("tool_call_id"))
            resp_blocks = _extract_hermes_blocks(text_val, "tool_response")
            if resp_blocks:
                for _, _, rm in resp_blocks:
                    r_name: str | None = explicit_name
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
                            tool_call_id=explicit_call_id or matched_id,
                            tool_name=r_name or matched_name or None,
                        )
                    )
            else:
                matched_id, matched_name = _pop_pending_call(explicit_name)
                messages.append(
                    Message(
                        step_index=step_idx,
                        role="tool",
                        content=text_val,
                        tool_call_id=explicit_call_id or matched_id,
                        tool_name=explicit_name or matched_name,
                    )
                )
        else:
            role = _normalize_role(raw_role)
            text_val = _coerce_content(val)
            tool_calls = _parse_tool_calls(item.get("tool_calls"), step_idx)
            if role == "assistant" and not tool_calls:
                xml_blocks = _extract_hermes_blocks(text_val, "tool_call")
                if xml_blocks:
                    parsed_ok = 0
                    used_ids: set[str] = set()
                    for _, _, raw_xml in xml_blocks:
                        call_seq += 1
                        try:
                            parsed_xml = json.loads(raw_xml)
                        except json.JSONDecodeError:
                            parsed_xml = None
                        if isinstance(parsed_xml, dict) and parsed_xml.get("name"):
                            parsed_ok += 1
                            args, raw_str, parse_err = _parse_tool_arguments(parsed_xml.get("arguments"))
                            base_id = _coerce_id(parsed_xml.get("id")) or f"call_hermes_{call_seq}"
                            cid = _unique_call_id(base_id, used_ids)
                            tool_calls.append(
                                ToolCall(
                                    id=cid,
                                    name=str(parsed_xml["name"]),
                                    arguments=args,
                                    raw_arguments=raw_str,
                                    parse_error=parse_err,
                                )
                            )
                    # Only strip when every block parsed; otherwise keep the raw
                    # text so a malformed call is visible instead of vanishing.
                    if parsed_ok == len(xml_blocks):
                        text_val = _strip_spans(
                            text_val, [(start, end) for start, end, _ in xml_blocks]
                        )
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
                        id=_coerce_id(ans.get("id")) or f"call_xlam_{idx + 1}",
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
    in_tok = _safe_int(usage.get("prompt_tokens") or usage.get("input_tokens"))
    out_tok = _safe_int(usage.get("completion_tokens") or usage.get("output_tokens"))
    tot_tok = _safe_int(usage.get("total_tokens")) or (in_tok + out_tok)
    model = raw.get("model")
    return TraceMetrics(
        total_latency_ms=_safe_float(raw.get("latency_ms")),
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
        cost_usd=_safe_float(raw.get("cost_usd")),
        model=str(model) if isinstance(model, (str, int)) and str(model).strip() else None,
    )


def _stable_trace_id(line_num: int, raw: dict[str, Any], source_label: str) -> str:
    candidate = _coerce_id(raw.get("trace_id") or raw.get("id"))
    if candidate:
        return candidate
    digest = hashlib.sha256(
        f"{source_label}:{line_num}:{json.dumps(raw, sort_keys=True, default=str)}".encode()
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
    session_id = _coerce_id(raw.get("session_id") or raw.get("conversation_id"))

    tool_defs = _parse_tool_definitions(
        raw.get("tools") if "tools" in raw else raw.get("tool_definitions") or raw.get("functions")
    )

    # (b) OpenAI chat-style JSONL & (c) HF messages+tools
    if isinstance(raw.get("messages"), list):
        messages = _parse_openai_messages(raw["messages"])
    elif isinstance(raw.get("output"), list) and any(
        isinstance(x, dict) and ("role" in x or str(x.get("type") or "").startswith(("function_call", "custom_tool_call")))
        for x in raw["output"]
    ):
        # OpenAI Responses-API export: structured output items, not plain text.
        prefix = raw["input"] if isinstance(raw.get("input"), list) else []
        messages = _parse_openai_messages([*prefix, *raw["output"]])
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
        if resp_text or any(k in raw for k in ("response", "output", "completion")):
            messages.append(Message(step_index=len(messages), role="assistant", content=resp_text))

    system_prompt = _coerce_content(raw.get("system_prompt") or raw.get("system") or "")
    created_at = _parse_timestamp(raw.get("created_at") or raw.get("timestamp"))
    raw_tags = raw.get("tags")
    if isinstance(raw_tags, str):
        tags = [raw_tags] if raw_tags.strip() else []
    elif isinstance(raw_tags, list):
        tags = [str(t) for t in raw_tags if isinstance(t, (str, int, float)) and str(t).strip()]
    else:
        tags = []
    raw_meta = raw.get("metadata")
    if isinstance(raw_meta, dict):
        metadata = dict(raw_meta)
    elif raw_meta is None:
        metadata = {}
    else:  # string/list metadata would crash dict(); preserve it visibly
        metadata = {"value": raw_meta}

    trace = CanonicalTrace(
        trace_id=trace_id,
        session_id=session_id,
        created_at=created_at,
        lineage=TraceLineage(
            source_platform=platform,  # type: ignore[arg-type]
            external_trace_id=_coerce_id(raw.get("id") or raw.get("trace_id")) or trace_id,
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
    """Import traces from a JSONL file into local SQLite store and return capability report.

    Malformed lines/records are skipped (and reported in ``warnings``) instead of
    aborting the whole file, so one corrupt export line cannot lose the rest.
    """
    text = path.read_text(encoding="utf-8-sig")  # tolerate a BOM from Windows exports
    stripped = text.lstrip()

    records: list[tuple[int, dict[str, Any]]] = []
    invalid: list[str] = []  # human-readable locations of skipped records

    def _collect(items: list[Any], locate) -> None:
        for n, item in enumerate(items, start=1):
            if isinstance(item, dict):
                records.append((locate(n), item))
            else:
                invalid.append(f"{locate(n)}: not a JSON object ({type(item).__name__})")

    loaded_whole: Any = None
    if stripped.startswith(("[", "{")):
        try:
            loaded_whole = json.loads(stripped)
        except json.JSONDecodeError:
            loaded_whole = None  # fall through to per-line JSONL parsing
    if isinstance(loaded_whole, list):
        _collect(loaded_whole, lambda n: n)
    elif isinstance(loaded_whole, dict):
        records.append((1, loaded_whole))
    else:
        if stripped.startswith("[") and loaded_whole is None and stripped:
            invalid.append("file: malformed JSON array (could not parse as a whole)")
        for line_num, line in enumerate(text.splitlines(), start=1):
            line_s = line.strip()
            if not line_s:
                continue
            try:
                item = json.loads(line_s)
            except json.JSONDecodeError as exc:
                invalid.append(f"line {line_num}: invalid JSON ({exc.msg})")
                continue
            if isinstance(item, dict):
                records.append((line_num, item))
            else:
                invalid.append(f"line {line_num}: not a JSON object ({type(item).__name__})")

    seen_ids: set[str] = set()
    unique_traces: list[CanonicalTrace] = []
    in_file_dups = 0

    for line_num, raw in records:
        try:
            trace = parse_trace_record(raw, line_num, source_label=source_label, redactor=redactor)
            if not trace.messages and not trace.tool_events:
                invalid.append(f"record {line_num}: no recognizable messages or tool events")
                continue
        except (ValueError, TypeError, KeyError, OverflowError, OSError) as exc:
            invalid.append(f"record {line_num}: could not parse ({type(exc).__name__})")
            continue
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
    if invalid:
        preview = "; ".join(invalid[:5])
        more = f"; ... (+{len(invalid) - 5} more)" if len(invalid) > 5 else ""
        warnings.append(f"Skipped {len(invalid)} malformed record(s): {preview}{more}")
    if in_file_dups:
        warnings.append(f"{in_file_dups} duplicate trace(s) within the file were skipped.")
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
