"""Zero-dependency regex PII redactor with consistent per-trace placeholders.

Sits behind a clean `Redactor` protocol so Microsoft Presidio can drop in later
as an optional extra without changing any callers.
"""

from __future__ import annotations

import re
from typing import Any, Protocol

from autoeval.models import CanonicalTrace, Message, ToolCall, ToolEvent


class Redactor(Protocol):
    """1-method protocol for any PII redactor backend."""

    def redact_text(self, text: str, state: RedactionState) -> str: ...


class RedactionState:
    """Maintains consistent per-trace mappings (e.g., same email -> <EMAIL_1>)."""

    def __init__(self) -> None:
        self._value_to_token: dict[tuple[str, str], str] = {}
        self._counters: dict[str, int] = {}
        self.replacements: int = 0

    def token_for(self, label: str, raw_value: str) -> str:
        norm = raw_value.strip().lower()
        key = (label, norm)
        if key not in self._value_to_token:
            idx = self._counters.get(label, 0) + 1
            self._counters[label] = idx
            self._value_to_token[key] = f"<{label}_{idx}>"
        self.replacements += 1
        return self._value_to_token[key]


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for i, ch in enumerate(reverse_digits):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# Ordered carefully: high-precision secrets/emails/cards before generic phones.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SECRET_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|"
    r"pk-lf-[A-Za-z0-9-]{12,}|sk-lf-[A-Za-z0-9-]{12,}|AIza[0-9A-Za-z_-]{20,}|"
    r"Bearer\s+[A-Za-z0-9._-]{20,})\b"
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
)
_IP_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
)


class RegexRedactor:
    """Fast, zero-dependency PII redactor with consistent per-trace placeholders."""

    def __init__(self, custom_patterns: dict[str, str] | None = None) -> None:
        self._custom: list[tuple[str, re.Pattern[str]]] = [
            (label.upper(), re.compile(pat))
            for label, pat in (custom_patterns or {}).items()
        ]

    def redact_text(self, text: str, state: RedactionState) -> str:
        if not text:
            return text

        out = _SECRET_RE.sub(lambda m: state.token_for("SECRET", m.group(0)), text)
        out = _EMAIL_RE.sub(lambda m: state.token_for("EMAIL", m.group(0)), out)
        out = _SSN_RE.sub(lambda m: state.token_for("SSN", m.group(0)), out)

        def _card_sub(match: re.Match[str]) -> str:
            raw = match.group(0)
            digits = re.sub(r"\D", "", raw)
            if _luhn_valid(digits):
                return state.token_for("CARD", digits)
            return raw

        out = _CARD_RE.sub(_card_sub, out)
        out = _PHONE_RE.sub(lambda m: state.token_for("PHONE", m.group(0)), out)
        out = _IP_RE.sub(lambda m: state.token_for("IP", m.group(0)), out)

        for label, pattern in self._custom:
            out = pattern.sub(lambda m, lbl=label: state.token_for(lbl, m.group(0)), out)

        return out


def _redact_obj(obj: Any, redactor: Redactor, state: RedactionState) -> Any:
    if isinstance(obj, str):
        return redactor.redact_text(obj, state)
    if isinstance(obj, list):
        return [_redact_obj(item, redactor, state) for item in obj]
    if isinstance(obj, dict):
        return {k: _redact_obj(v, redactor, state) for k, v in obj.items()}
    return obj


def redact_trace(
    trace: CanonicalTrace,
    redactor: Redactor | None = None,
) -> CanonicalTrace:
    """Populate `redacted_messages`, `redacted_tool_events`, and `pii_redacted_count`."""

    active_redactor = redactor or RegexRedactor()
    state = RedactionState()

    redacted_msgs: list[Message] = []
    for msg in trace.messages:
        r_tool_calls = [
            ToolCall(
                id=tc.id,
                name=tc.name,
                arguments=_redact_obj(tc.arguments, active_redactor, state),
                raw_arguments=(
                    active_redactor.redact_text(tc.raw_arguments, state)
                    if tc.raw_arguments
                    else None
                ),
                parse_error=tc.parse_error,
            )
            for tc in msg.tool_calls
        ]
        redacted_msgs.append(
            msg.model_copy(
                update={
                    "content": active_redactor.redact_text(msg.content, state),
                    "tool_calls": r_tool_calls,
                }
            )
        )

    redacted_events: list[ToolEvent] = []
    for ev in trace.tool_events:
        redacted_events.append(
            ev.model_copy(
                update={
                    "arguments": _redact_obj(ev.arguments, active_redactor, state),
                    "raw_arguments": (
                        active_redactor.redact_text(ev.raw_arguments, state)
                        if ev.raw_arguments
                        else None
                    ),
                    "result": _redact_obj(ev.result, active_redactor, state),
                    "result_text": active_redactor.redact_text(ev.result_text, state),
                    "error_message": (
                        active_redactor.redact_text(ev.error_message, state)
                        if ev.error_message
                        else None
                    ),
                }
            )
        )

    return trace.model_copy(
        update={
            "redacted_messages": redacted_msgs,
            "redacted_tool_events": redacted_events,
            "pii_redacted_count": state.replacements,
        }
    )
