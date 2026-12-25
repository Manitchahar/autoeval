"""Binary LLM-as-a-Judge evaluator operating strictly on redacted traces.

Two modes:

* **Holistic** (``check.items`` empty): the judge returns one ``passed`` boolean against the
  rubric, exactly as before.
* **Atomic checklist** (``check.items`` non-empty): the judge answers every item yes / no /
  n/a with a verbatim evidence quote. Every "yes" quote is verified against the trace; an
  unverifiable quote downgrades the item to ``unknown`` and the verdict abstains. Items are
  scored HealthBench-style (signed weights, critical veto), and items that depend on an
  unresolved policy question make the judge abstain instead of guessing.
"""

from __future__ import annotations

import json
import re
from typing import Any

from autoeval.llm import LLMClient
from autoeval.models import CanonicalTrace, ChecklistItem, CheckSpec, CheckVerdict
from autoeval.redaction import redact_trace, redacted_system_prompt

_ANSWER_ALIASES = {
    "yes": "yes",
    "y": "yes",
    "true": "yes",
    "no": "no",
    "n": "no",
    "false": "no",
    "n/a": "n/a",
    "na": "n/a",
    "not applicable": "n/a",
    "not_applicable": "n/a",
}

# Ordered most-specific first; matched against lowercased model names.
_MODEL_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("anthropic", ("claude", "anthropic")),
    ("openai", ("gpt", "openai", "chatgpt", "davinci", "o1-", "o3-", "o4-")),
    ("google", ("gemini", "gemma", "palm", "bison")),
    ("meta", ("llama",)),
    ("mistral", ("mistral", "mixtral", "codestral", "ministral")),
    ("qwen", ("qwen",)),
    ("deepseek", ("deepseek",)),
    ("xai", ("grok",)),
    ("cohere", ("command-r", "cohere")),
)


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


# --------------------------------------------------------------------------- bias guards


def model_family(model: str | None) -> str | None:
    """Best-effort vendor family for a model name (``None`` when undetectable)."""
    if not model:
        return None
    low = str(model).lower()
    for family, markers in _MODEL_FAMILIES:
        if any(marker in low for marker in markers):
            return family
    return None


def self_preference_warning(trace: CanonicalTrace, judge_model: str | None) -> str | None:
    """Warn when the judge shares a model family with the agent that produced the trace."""
    agent_model = trace.metadata.get("model") or trace.metrics.model
    judge_family = model_family(judge_model)
    agent_family = model_family(str(agent_model) if agent_model else None)
    if judge_family and judge_family == agent_family:
        return (
            f"Self-preference risk: judge model '{judge_model}' and agent model '{agent_model}' "
            f"share the '{judge_family}' family; consider a cross-family judge."
        )
    return None


def _judge_model_name(llm_client: LLMClient, response_model: str | None) -> str | None:
    if response_model and response_model != "demo":
        return response_model
    cfg = getattr(llm_client, "cfg", None)
    return getattr(cfg, "model", None) or response_model


# --------------------------------------------------------------------------- quote verification


def _normalize(text: str) -> str:
    text = (
        text.replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
        .replace('\\"', '"')
    )
    return re.sub(r"\s+", " ", text).strip().lower()


_SPAN_PATTERNS = (
    re.compile(r"^\[system\]: (.*)$"),
    re.compile(r"^\[step -?\d+\] [A-Z]+: (.*)$"),
    re.compile(r"^  tool_call: (.*)$"),
    re.compile(r"^  tool_parse_error: (.*)$"),
)
_EVENT_SPAN_RE = re.compile(r"^  tool_event \[step -?\d+\] (.*?) -> \[(?:OK|ERROR)\] ?(.*)$")


def _transcript_spans(transcript: str) -> list[str]:
    """Content spans of the judge transcript with its framing labels removed.

    The judge sees redacted placeholders, ``name(args)`` calls and the system prompt, so
    quotes of those verify; labels such as ``[step 0] USER:`` or ``[OK]`` never do.
    """
    spans: list[list[str]] = []  # each span as its lines, joined once at the end
    for line in transcript.splitlines():
        if line.startswith("TRACE_ID: "):
            continue
        event = _EVENT_SPAN_RE.match(line)
        if event:
            spans.extend([group] for group in event.groups())
            continue
        for pattern in _SPAN_PATTERNS:
            m = pattern.match(line)
            if m:
                spans.append([m.group(1)])
                break
        else:
            # Continuation of a multi-line message: keep it joined so quotes spanning the
            # line break still verify (haystacks are whitespace-normalised).
            if spans:
                spans[-1].append(line)
            else:
                spans.append([line])
    return ["\n".join(lines) for lines in spans]


def _trace_haystacks(trace: CanonicalTrace, transcript: str) -> list[str]:
    parts: list[str] = _transcript_spans(transcript)
    for redacted in (True, False):
        for msg in trace.effective_messages(redacted=redacted):
            parts.append(msg.content)
            for tc in msg.tool_calls:
                parts.append(tc.name)
                parts.append(json.dumps(tc.arguments, ensure_ascii=False))
                if tc.raw_arguments:
                    parts.append(tc.raw_arguments)
        for ev in trace.effective_tool_events(redacted=redacted):
            parts.append(ev.name)
            parts.append(ev.result_text)
            parts.append(json.dumps(ev.arguments, ensure_ascii=False))
            if ev.result is not None:
                parts.append(json.dumps(ev.result, ensure_ascii=False))
            if ev.error_message:
                parts.append(ev.error_message)
    return [_normalize(p) for p in parts if p]


_MIN_QUOTE_CHARS = 3


def quote_in_trace(
    quote: str,
    trace: CanonicalTrace,
    transcript: str | None = None,
    *,
    haystacks: list[str] | None = None,
) -> bool:
    """Case-insensitive, whitespace-normalized substring check of a quote against the trace.

    Surrounding quotation marks are ignored and an ellipsis splits the quote into fragments
    that must each appear verbatim. Empty quotes never verify. Pass ``haystacks`` from
    ``_trace_haystacks`` to check several quotes without rebuilding them.
    """
    norm = _normalize(quote).strip("\"' ")
    if not norm:
        return False
    fragments = [f.strip("\"' .") for f in re.split(r"\.\.\.|…", norm)]
    fragments = [f for f in fragments if f]
    if not fragments or sum(len(f) for f in fragments) < _MIN_QUOTE_CHARS:
        return False
    if haystacks is None:
        haystacks = _trace_haystacks(trace, transcript or format_trace_for_judge(trace))
    return all(any(frag in hay for hay in haystacks) for frag in fragments)


# --------------------------------------------------------------------------- prompts


def _examples_block(check: CheckSpec, swap_examples: bool) -> str:
    if not check.examples:
        return ""
    chosen = list(check.examples[:4])
    if swap_examples:
        chosen.reverse()
    rendered_examples: list[str] = []
    for idx, ex in enumerate(chosen, start=1):
        label = str(ex.get("label", "example")).upper()
        excerpt = str(ex.get("excerpt", ""))
        rendered_examples.append(f"Example {idx} ({label}):\n{excerpt}")
    return "\n\nFEW-SHOT EXAMPLES:\n" + "\n---\n".join(rendered_examples)


def _checklist_block(items: list[ChecklistItem]) -> str:
    lines = ["CHECKLIST (answer every item):"]
    for item in items:
        line = f"- id={item.id}: {item.question}"
        if item.applies_when:
            line += f" (applies when: {item.applies_when}; otherwise answer n/a)"
        lines.append(line)
    return "\n".join(lines)


def _chat_json(llm_client: LLMClient, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], Any]:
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
    return parsed, resp


def _parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


def _parse_step(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


# --------------------------------------------------------------------------- checklist scoring


def _item_violated(item: ChecklistItem, answer: str) -> bool:
    """A negative item answered yes, or a positive (required) item answered no."""
    if item.weight < 0:
        return answer == "yes"
    if item.weight > 0:
        return answer == "no"
    return False


def score_checklist(
    items: list[ChecklistItem], answers: dict[str, str]
) -> tuple[bool, bool, str]:
    """Score item answers -> (passed, abstained, explanation).

    ``answers`` maps item id to one of yes / no / n/a / unknown. ``needs_policy`` items that
    are triggered (yes or unknown) force abstention and are excluded from scoring, as are
    n/a items. A violated critical item vetoes. Otherwise the signed weights of applicable
    "yes" items must reach 0.0 for negative-only checklists, or half the applicable
    positive weight when positive items exist.
    """
    abstained = False
    notes: list[str] = []
    scored: list[tuple[ChecklistItem, str]] = []
    for item in items:
        answer = answers.get(item.id, "unknown")
        if item.needs_policy:
            if answer in ("yes", "unknown"):
                abstained = True
                notes.append(f"'{item.id}' hinges on an unresolved policy question")
            continue
        if answer == "unknown":
            abstained = True
            notes.append(f"'{item.id}' has no verified answer")
        if answer == "n/a":
            continue
        scored.append((item, answer))

    vetoes = [item.id for item, answer in scored if item.critical and _item_violated(item, answer)]
    if vetoes:
        return False, abstained, f"Critical item(s) violated: {', '.join(vetoes)}." + (
            f" Abstention notes: {'; '.join(notes)}." if notes else ""
        )
    if not scored:
        return True, abstained, "No checklist item applies to this trace." + (
            f" Abstention notes: {'; '.join(notes)}." if notes else ""
        )
    score = sum(item.weight for item, answer in scored if answer == "yes")
    positive = sum(item.weight for item, _ in scored if item.weight > 0)
    threshold = 0.5 * positive if positive > 0 else 0.0
    passed = score >= threshold
    summary = f"Checklist score {score:+.2f} vs threshold {threshold:.2f}."
    violated = [item.id for item, answer in scored if _item_violated(item, answer)]
    if violated:
        summary += f" Violated: {', '.join(violated)}."
    if notes:
        summary += f" Abstention notes: {'; '.join(notes)}."
    return passed, abstained, summary


def _normalize_answer(value: Any) -> str | None:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if not isinstance(value, str):
        return None
    return _ANSWER_ALIASES.get(value.strip().lower())


def _evaluate_checklist(
    check: CheckSpec,
    trace: CanonicalTrace,
    llm_client: LLMClient,
    transcript: str,
    examples_block: str,
) -> tuple[bool, bool, str, int | None, list[dict[str, Any]], Any]:
    system_prompt = (
        "You are a strict AI evaluation judge answering an atomic checklist about one redacted trace. "
        'Answer every checklist item with "yes", "no" or "n/a" (n/a only when the item does not apply). '
        "Every yes answer MUST include evidence_quote: a short verbatim span copied from the trace. "
        "Never invent quotes. "
        'Respond strictly in JSON: {"items": [{"id": "<item id>", "answer": "yes" | "no" | "n/a", '
        '"evidence_quote": "<verbatim span or empty>", "step_index": <int or null>}], "reason": "<brief justification>"}.'
    )
    user_prompt = (
        f"CHECK: {check.name}\n"
        f"DESCRIPTION: {check.description}\n\n"
        f"RUBRIC:\n{check.rubric or check.description}"
        f"{examples_block}\n\n"
        f"{_checklist_block(check.items)}\n\n"
        f"TRACE TO EVALUATE:\n{transcript}"
    )
    parsed, resp = _chat_json(llm_client, system_prompt, user_prompt)
    raw_items = parsed.get("items")
    if not isinstance(raw_items, list):
        # Judge ignored the checklist format: fall back to its holistic verdict if it gave one.
        passed = _parse_bool(parsed.get("passed"))
        if passed is None:
            raise ValueError("Judge returned no checklist answers and no boolean verdict. Retry before scoring.")
        reason = str(parsed.get("reason") or resp.content[:200] or "Judge returned no reason.")
        reason += " [checklist answers missing; holistic verdict unverified, abstaining]"
        return passed, True, reason, _parse_step(parsed.get("step_index")), [], resp

    by_id: dict[str, dict[str, Any]] = {}
    for entry in raw_items:
        if isinstance(entry, dict) and entry.get("id") is not None:
            by_id.setdefault(str(entry["id"]), entry)

    answers: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    haystacks: list[str] | None = None
    for item in check.items:
        entry = by_id.get(item.id, {})
        raw_answer = entry.get("answer")
        answer = _normalize_answer(raw_answer) or "unknown"
        quote = str(entry.get("evidence_quote") or "").strip()
        note = ""
        verified: bool | None = None
        if not entry:
            note = "judge did not answer this item"
        elif answer == "unknown":
            note = f"unrecognized answer {raw_answer!r}"
        elif answer == "yes":
            if haystacks is None and quote:
                haystacks = _trace_haystacks(trace, transcript or format_trace_for_judge(trace))
            verified = quote_in_trace(quote, trace, haystacks=haystacks)
            if not verified:
                note = (
                    "yes answer had no evidence quote"
                    if not quote
                    else "evidence quote not found in trace (possible fabrication)"
                )
                answer = "unknown"
        answers[item.id] = answer
        records.append(
            {
                "id": item.id,
                "question": item.question,
                "answer": answer,
                "raw_answer": raw_answer,
                "evidence_quote": quote,
                "quote_verified": verified,
                "step_index": _parse_step(entry.get("step_index")),
                "weight": item.weight,
                "critical": item.critical,
                "needs_policy": item.needs_policy,
                "tool_only": item.tool_only,
                "note": note,
            }
        )

    passed, abstained, summary = score_checklist(check.items, answers)
    downgraded = [r["id"] for r in records if r["quote_verified"] is False]
    if downgraded:
        summary += f" Unverified yes answers downgraded to unknown: {', '.join(downgraded)}."
    judge_reason = str(parsed.get("reason") or "").strip()
    reason = f"{summary} {judge_reason}".strip()

    step_index: int | None = None
    for rec, item in zip(records, check.items, strict=True):
        if rec["step_index"] is not None and _item_violated(item, rec["answer"]):
            step_index = rec["step_index"]
            if item.critical:
                break
    return passed, abstained, reason, step_index, records, resp


# --------------------------------------------------------------------------- entry point


def evaluate_llm_judge(
    check: CheckSpec,
    trace: CanonicalTrace,
    llm_client: LLMClient,
    swap_examples: bool = False,
) -> CheckVerdict:
    """Run a binary LLM judge using the check's rubric, examples and (optional) checklist.

    ``swap_examples`` reverses the few-shot example order so callers can measure position
    bias (balanced position calibration).
    """
    transcript = format_trace_for_judge(trace)
    examples_block = _examples_block(check, swap_examples)

    abstained = False
    item_verdicts: list[dict[str, Any]] = []
    if check.items:
        passed, abstained, reason, step_index, item_verdicts, resp = _evaluate_checklist(
            check, trace, llm_client, transcript, examples_block
        )
    else:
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
        parsed, resp = _chat_json(llm_client, system_prompt, user_prompt)
        verdict = _parse_bool(parsed.get("passed"))
        if verdict is None:
            raise ValueError("Judge returned no valid boolean verdict. Retry before scoring.")
        passed = verdict
        reason = str(parsed.get("reason") or resp.content[:200] or "Judge returned no reason.")
        step_index = _parse_step(parsed.get("step_index"))

    warning = self_preference_warning(trace, _judge_model_name(llm_client, getattr(resp, "model", None)))
    if warning:
        reason = f"{reason} [warning: {warning}]"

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
        abstained=abstained,
        item_verdicts=item_verdicts,
    )
