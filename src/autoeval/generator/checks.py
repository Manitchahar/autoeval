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


def _excerpt_for_trace(trace: CanonicalTrace, max_chars: int = 700) -> str:
    text = format_redacted_trace_summary(trace)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n..."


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
    examples: list[dict[str, Any]] = []

    # Up to 1 fail excerpt from this mode's traces (or 2 if no pass trace exists)
    fail_traces = [traces_by_id[tid] for tid in mode.trace_ids if tid in traces_by_id]
    pass_trace = next(
        (tr for tid, tr in traces_by_id.items() if tid not in all_failing_trace_ids),
        None,
    )

    if fail_traces:
        ft = fail_traces[0]
        examples.append(
            {
                "label": "fail",
                "trace_id": ft.trace_id,
                "excerpt": _excerpt_for_trace(ft),
            }
        )
    if pass_trace is not None:
        examples.append(
            {
                "label": "pass",
                "trace_id": pass_trace.trace_id,
                "excerpt": _excerpt_for_trace(pass_trace),
            }
        )
    elif len(fail_traces) > 1:
        ft2 = fail_traces[1]
        examples.append(
            {
                "label": "fail",
                "trace_id": ft2.trace_id,
                "excerpt": _excerpt_for_trace(ft2),
            }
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

    return ChecksFile(version=1, policy_path=policy_path, checks=checks)
