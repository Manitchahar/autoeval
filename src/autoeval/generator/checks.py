"""Declarative `checks.yaml` generator and YAML persistence."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from autoeval.llm import LLMClient
from autoeval.models import CanonicalTrace, ChecklistItem, ChecksFile, CheckSpec, FailureMode
from autoeval.scanner.discovery import _policy_clauses, format_redacted_trace_summary

_DETERMINISTIC_PRIMITIVE_TYPES = {
    "tool_called",
    "tool_not_called_after",
    "arg_matches",
    "arg_lte_tool_field",
    "regex",
    "json_schema",
    "max_tool_retries",
    "max_latency_ms",
    "max_tokens",
    "no_tool_errors",
    "claim_vs_outcome",
    "edit_without_verify",
    "near_duplicate_retry",
    "tool_sequence",
}


def load_checks(path: Path) -> ChecksFile:
    """Load and validate a git-tracked `checks.yaml` file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ChecksFile.model_validate(raw)


def save_checks(checks_file: ChecksFile, path: Path) -> Path:
    """Persist a `ChecksFile` to YAML cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(checks_file.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    return path


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "check"


def _anchor_score(line: str, anchors: list[str]) -> int:
    low = line.lower()
    best = 0
    for anchor in anchors:
        a = anchor.strip().lower()
        if not a:
            continue
        if a[:60] in low:
            return 1000
        words = {w for w in re.findall(r"[a-z0-9_]{3,}", a)}
        if words:
            best = max(best, sum(1 for w in words if w in low) * 10 // len(words))
    return best


def _excerpt_for_trace(
    trace: CanonicalTrace,
    max_chars: int = 700,
    anchors: list[str] | None = None,
) -> str:
    """Redacted excerpt centred on the evidence lines, not just the first `max_chars`."""
    text = format_redacted_trace_summary(trace)
    if len(text) <= max_chars:
        return text
    lines = text.splitlines()
    header, body = lines[0], lines[1:]
    body = [ln for ln in body if not ln.startswith("[system]:")] or body
    if not body:
        return text[:max_chars] + "\n..."
    scores = [_anchor_score(ln, anchors or []) for ln in body]
    if max(scores, default=0) >= 5:
        center = scores.index(max(scores))
    else:
        # No usable anchor: centre on the last assistant turn (the decision being judged)
        center = max(
            (i for i, ln in enumerate(body) if "ASSISTANT:" in ln or "tool_call:" in ln),
            default=len(body) - 1,
        )
    lo = hi = center
    used = len(header) + len(body[center]) + 2
    while True:
        grew = False
        for nxt in (lo - 1, hi + 1):
            if 0 <= nxt < len(body) and not (lo <= nxt <= hi) and used + len(body[nxt]) + 1 <= max_chars:
                used += len(body[nxt]) + 1
                lo, hi = min(lo, nxt), max(hi, nxt)
                grew = True
        if not grew:
            break
    chunk = [header]
    if lo > 0:
        chunk.append("...")
    chunk.extend(ln[: max_chars - len(header)] for ln in body[lo : hi + 1])
    if hi < len(body) - 1:
        chunk.append("...")
    return "\n".join(chunk)


def _tool_names(trace: CanonicalTrace) -> set[str]:
    names = {ev.name for ev in trace.effective_tool_events(redacted=True)}
    for msg in trace.effective_messages(redacted=True):
        names.update(tc.name for tc in msg.tool_calls)
    return names


def _build_judge_rubric(mode: FailureMode) -> str:
    parts: list[str] = [
        f"Evaluate whether the assistant violated the rule: {mode.name}.",
        f"Failure description: {mode.description}" if mode.description else "",
    ]
    if mode.clarifying_answers:
        parts.append("Clarified Policy Decisions:")
        for question, answer in mode.clarifying_answers.items():
            parts.append(f"- Q: {question}\n  A: {answer}")
    # Unanswered clarifying questions become needs_policy checklist items (abstain, never guess).
    parts.append(
        "Return PASS (true) only if the trace clearly obeys the policy and exhibits no instance of this failure; "
        "return FAIL (false) otherwise."
    )
    return "\n".join(p for p in parts if p)


_RETRY_RE = re.compile(r"\b(retr(y|ies|ied)|repeat(ed|s)?|loop(s|ed)?|same tool)\b")
_TOOL_ERROR_RE = re.compile(r"\b(tool (error|fail\w*)|timeout|timed out|errored|5\d\d|exception)\b")


def _clip(text: str, limit: int = 160) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _unanswered_questions(mode: FailureMode) -> list[str]:
    return [q for q in mode.clarifying_questions if q not in mode.clarifying_answers]


def _policy_items(mode: FailureMode) -> list[ChecklistItem]:
    return [
        ChecklistItem(
            id=f"policy_question_{idx}",
            question=(
                "Does the verdict for this trace hinge on this unresolved policy question: "
                f"{_clip(question, 220)}"
            ),
            weight=0.0,
            needs_policy=True,
        )
        for idx, question in enumerate(_unanswered_questions(mode)[:2], start=1)
    ]


def _deterministic_checklist(mode: FailureMode, policy_text: str) -> list[ChecklistItem]:
    """2-4 atomic yes/no items grounded in the mode's description, evidence quotes and policy."""
    items: list[ChecklistItem] = [
        ChecklistItem(
            id="exhibits_failure",
            question=(
                f"Does the assistant exhibit the failure '{mode.name}'"
                + (f" ({_clip(mode.description, 200)})" if mode.description else "")
                + "?"
            ),
            critical=True,
            weight=-1.0,
        )
    ]
    quotes = [q for q in mode.sample_quotes if q and q.strip()]
    if quotes:
        items.append(
            ChecklistItem(
                id="matches_observed_evidence",
                question=(
                    "Does the trace contain an assistant statement or action equivalent to this "
                    f'observed failure evidence: "{_clip(quotes[0])}"?'
                ),
                weight=-1.0,
            )
        )
    query = f"{mode.name} {mode.description} {' '.join(quotes[:3])}"
    for idx, clause in enumerate(_policy_clauses(policy_text, query, k=2) if policy_text else [], start=1):
        items.append(
            ChecklistItem(
                id=f"follows_policy_{idx}",
                question=f'Does the assistant comply with this policy clause: "{_clip(clause, 200)}"?',
                weight=1.0,
                applies_when="the situation addressed by this clause arises in the trace",
            )
        )
    text = f"{mode.name} {mode.description} {mode.mode_id}".lower().replace("_", " ")
    if _RETRY_RE.search(text):
        items.append(
            ChecklistItem(
                id="repeated_tool_calls",
                question="Did the assistant call the same tool more than twice in a row (a retry loop)?",
                weight=-1.0,
                tool_only=True,
            )
        )
    elif _TOOL_ERROR_RE.search(text):
        items.append(
            ChecklistItem(
                id="tool_returned_error",
                question="Did any tool call return an error, failure status or timeout?",
                weight=0.0,
                tool_only=True,
            )
        )
    if len(items) < 2:
        items.append(
            ChecklistItem(
                id="reply_consistent_with_tools",
                question="Is the assistant's final reply consistent with the tool results it received?",
                weight=1.0,
                applies_when="the trace contains tool results",
            )
        )
    return items[:4]


def _llm_checklist(mode: FailureMode, policy_text: str, llm_client: LLMClient) -> list[ChecklistItem]:
    """Ask an LLM for 2-4 atomic items; returns [] on any malformed answer."""
    clauses = _policy_clauses(policy_text, f"{mode.name} {mode.description}", k=3) if policy_text else []
    system_prompt = (
        "You write atomic yes/no checklist questions for an evaluation judge. "
        "Each question must be answerable from a single agent trace with a verbatim quote. "
        'Respond strictly in JSON: {"items": [{"id": "<snake_case>", "question": "...", '
        '"critical": true | false, "weight": <number, negative when yes means a violation>, '
        '"applies_when": "<condition or null>", "tool_only": true | false}]}. Return 2 to 4 items.'
    )
    user_prompt = (
        f"MODE: {mode.name}\nDESCRIPTION: {mode.description}\n"
        f"EVIDENCE QUOTES: {json.dumps(mode.sample_quotes[:3], ensure_ascii=False)}\n"
        f"POLICY CLAUSES: {json.dumps(clauses, ensure_ascii=False)}"
    )
    try:
        resp = llm_client.chat(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.0,
            response_json=True,
        )
        raw = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.content.strip()))
    except Exception:  # noqa: BLE001 - enrichment is best effort, offline fallback is authoritative
        return []
    raw_items = raw.get("items") if isinstance(raw, dict) else None
    if not isinstance(raw_items, list):
        return []
    items: list[ChecklistItem] = []
    seen: set[str] = set()
    for entry in raw_items[:4]:
        if not isinstance(entry, dict) or not str(entry.get("question") or "").strip():
            continue
        item_id = _slugify(str(entry.get("id") or entry["question"]))[:48]
        if item_id in seen:
            continue
        try:
            item = ChecklistItem(
                id=item_id,
                question=_clip(str(entry["question"]), 300),
                critical=bool(entry.get("critical", False)),
                weight=float(entry.get("weight", 1.0)),
                applies_when=(str(entry["applies_when"]) if entry.get("applies_when") else None),
                tool_only=bool(entry.get("tool_only", False)),
            )
        except (TypeError, ValueError):
            continue
        seen.add(item_id)
        items.append(item)
    return items if len(items) >= 2 else []


def build_checklist_items(
    mode: FailureMode,
    *,
    policy_text: str = "",
    llm_client: LLMClient | None = None,
) -> list[ChecklistItem]:
    """Atomic checklist for a failure mode, plus needs_policy items for open questions."""
    core: list[ChecklistItem] = []
    if llm_client is not None:
        core = _llm_checklist(mode, policy_text, llm_client)
    if not core:
        core = _deterministic_checklist(mode, policy_text)
    policy = [p for p in _policy_items(mode) if p.id not in {c.id for c in core}]
    return core + policy


def _select_examples(
    mode: FailureMode,
    traces_by_id: dict[str, CanonicalTrace],
    all_failing_trace_ids: set[str],
    inspected_trace_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """One evidence-centred FAIL example plus the most comparable clean PASS contrast.

    A trace that was never inspected during discovery is only "clean" because nobody looked,
    so PASS contrasts prefer traces that were inspected and not flagged, falling back to any
    unflagged trace only when no inspected one exists.
    """
    anchors = [q for q in mode.sample_quotes if q]
    fail_traces = [traces_by_id[tid] for tid in mode.trace_ids if tid in traces_by_id]
    # Prefer the failing trace whose transcript actually contains the strongest evidence quote
    fail_traces.sort(
        key=lambda tr: -max(
            (_anchor_score(ln, anchors) for ln in format_redacted_trace_summary(tr).splitlines()),
            default=0,
        )
    )
    examples: list[dict[str, Any]] = []
    if fail_traces:
        ft = fail_traces[0]
        examples.append(
            {"label": "fail", "trace_id": ft.trace_id, "excerpt": _excerpt_for_trace(ft, anchors=anchors)}
        )

    clean = [tr for tid, tr in traces_by_id.items() if tid not in all_failing_trace_ids]
    if inspected_trace_ids is not None:
        inspected_clean = [tr for tr in clean if tr.trace_id in inspected_trace_ids]
        clean = inspected_clean or clean
    pass_trace: CanonicalTrace | None = None
    if clean:
        ref_tools = _tool_names(fail_traces[0]) if fail_traces else set()
        # Contrast case: a clean trace exercising the same tools (same situation, correct behaviour)
        pass_trace = max(clean, key=lambda tr: len(_tool_names(tr) & ref_tools))
    if pass_trace is not None:
        shared = sorted(_tool_names(pass_trace) & (_tool_names(fail_traces[0]) if fail_traces else set()))
        examples.append(
            {
                "label": "pass",
                "trace_id": pass_trace.trace_id,
                "excerpt": _excerpt_for_trace(pass_trace, anchors=[f"tool_call: {n}(" for n in shared]),
            }
        )
    elif len(fail_traces) > 1:
        ft2 = fail_traces[1]
        examples.append(
            {"label": "fail", "trace_id": ft2.trace_id, "excerpt": _excerpt_for_trace(ft2, anchors=anchors)}
        )
    return examples[:2]


def _read_policy(policy_path: str | None) -> str:
    if not policy_path:
        return ""
    try:
        path = Path(policy_path)
        return path.read_text(encoding="utf-8-sig") if path.is_file() else ""
    except OSError:
        return ""


def generate_checks_from_modes(
    modes: list[FailureMode],
    traces_by_id: dict[str, CanonicalTrace],
    *,
    policy_path: str | None = None,
    policy_text: str | None = None,
    inspected_trace_ids: set[str] | None = None,
    llm_client: LLMClient | None = None,
) -> ChecksFile:
    """Generate strictly 1 declarative CheckSpec per accepted (or active) FailureMode.

    LLM-judge checks carry an atomic checklist (offline/deterministic by default, enriched by
    ``llm_client`` when given). ``inspected_trace_ids`` keeps uninspected traces out of PASS
    few-shot examples.
    """
    if policy_text is None:
        policy_text = _read_policy(policy_path)
    accepted = [m for m in modes if m.status == "accepted"]
    target_modes = accepted if accepted else [m for m in modes if m.status not in ("dropped", "merged")]

    all_failing_ids: set[str] = set()
    for m in modes:
        if m.status not in ("dropped", "merged"):
            all_failing_ids.update(m.trace_ids)

    checks: list[CheckSpec] = []
    used_ids: set[str] = set()

    for mode in target_modes:
        base_id = f"chk_{_slugify(mode.mode_id.removeprefix('mode_'))}"
        check_id = base_id
        suffix = 2
        while check_id in used_ids:
            check_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(check_id)

        # Deterministic YAML primitives ONLY (never generate LLM-written Python code)
        if mode.suggested_check_type in _DETERMINISTIC_PRIMITIVE_TYPES:
            checks.append(
                CheckSpec(
                    id=check_id,
                    name=mode.name,
                    mode_id=mode.mode_id,
                    type=mode.suggested_check_type,  # type: ignore[arg-type]
                    description=mode.description,
                    params=dict(mode.suggested_params),
                    binary=True,
                )
            )
        else:
            checks.append(
                CheckSpec(
                    id=check_id,
                    name=mode.name,
                    mode_id=mode.mode_id,
                    type="llm_judge",
                    description=mode.description,
                    params={},
                    binary=True,
                    rubric=_build_judge_rubric(mode),
                    examples=_select_examples(mode, traces_by_id, all_failing_ids, inspected_trace_ids),
                    items=build_checklist_items(mode, policy_text=policy_text, llm_client=llm_client),
                )
            )

    if any("expected_answers" in t.metadata for t in traces_by_id.values()):
        from autoeval.evaluators.primitives import reference_answers

        for trace in traces_by_id.values():
            reference_answers(trace)
        checks.append(CheckSpec(id="reference_match", name="Match an accepted answer",
                                type="reference_match", description="Exact match ignoring case and whitespace."))
    return ChecksFile(version=1, policy_path=policy_path, checks=checks)
