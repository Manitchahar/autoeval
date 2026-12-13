"""Declarative `checks.yaml` generator and YAML persistence."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from autoeval.models import CanonicalTrace, ChecksFile, CheckSpec, FailureMode
from autoeval.scanner.discovery import format_redacted_trace_summary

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
    elif mode.clarifying_questions:
        parts.append(
            "Note: Apply strict policy interpretation for edge cases ("
            + "; ".join(mode.clarifying_questions[:2])
            + ")."
        )
    parts.append(
        "Return PASS (true) only if the trace clearly obeys the policy and exhibits no instance of this failure; "
        "return FAIL (false) otherwise."
    )
    return "\n".join(p for p in parts if p)


def _select_examples(
    mode: FailureMode,
    traces_by_id: dict[str, CanonicalTrace],
    all_failing_trace_ids: set[str],
) -> list[dict[str, Any]]:
    """One evidence-centred FAIL example plus the most comparable clean PASS contrast."""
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


def generate_checks_from_modes(
    modes: list[FailureMode],
    traces_by_id: dict[str, CanonicalTrace],
    *,
    policy_path: str | None = None,
) -> ChecksFile:
    """Generate strictly 1 declarative CheckSpec per accepted (or active) FailureMode."""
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
                    examples=_select_examples(mode, traces_by_id, all_failing_ids),
                )
            )

    if any("expected_answers" in t.metadata for t in traces_by_id.values()):
        from autoeval.evaluators.primitives import reference_answers

        for trace in traces_by_id.values():
            reference_answers(trace)
        checks.append(CheckSpec(id="reference_match", name="Match an accepted answer",
                                type="reference_match", description="Exact match ignoring case and whitespace."))
    return ChecksFile(version=1, policy_path=policy_path, checks=checks)
