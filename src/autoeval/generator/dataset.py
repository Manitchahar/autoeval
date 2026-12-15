"""Balanced, deduplicated, policy-backed regression set builder."""

from __future__ import annotations

import json
import math
from pathlib import Path

from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    FailureMode,
    RegressionCase,
    RegressionSet,
)
from autoeval.scanner.deterministic import scan_trace_deterministic


def load_regression_set(path: Path) -> RegressionSet:
    """Load and validate a git-tracked `regression_set.json` file."""
    return RegressionSet.model_validate_json(path.read_text(encoding="utf-8"))


def save_regression_set(reg_set: RegressionSet, path: Path) -> Path:
    """Persist a `RegressionSet` as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(reg_set.model_dump_json(indent=2), encoding="utf-8")
    return path


def _normalize_text(text: str) -> str:
    # Preserve non-Latin words, code punctuation, signed amounts and identifiers.
    return " ".join(text.split())


def _first_user_message(trace: CanonicalTrace) -> str:
    for msg in trace.effective_messages(redacted=True):
        if msg.role == "user" and msg.content.strip():
            return msg.content.strip()
    return ""


def _last_assistant_message(trace: CanonicalTrace) -> str:
    for msg in reversed(trace.effective_messages(redacted=True)):
        if msg.role == "assistant":
            return msg.content.strip()
    return ""


def _dedup_signature(trace: CanonicalTrace) -> tuple[tuple[str, ...], tuple[str, ...]]:
    user_norm = tuple(_normalize_text(m.content) for m in trace.effective_messages() if m.role == "user")
    events = trace.effective_tool_events(redacted=True)
    if events:
        tool_seq = tuple(ev.name for ev in events)
    else:
        tool_seq = tuple(
            tc.name
            for m in trace.effective_messages(redacted=True)
            if m.role == "assistant"
            for tc in m.tool_calls
        )
    return (user_norm, tool_seq)


def _compute_replay_step_index(trace: CanonicalTrace) -> int | None:
    """Pick the assistant decision step to replay.

    - If a tool returned an error, replay the assistant step right after the error.
    - Else if an assistant step invoked a mutating action after a prior lookup tool,
      replay that action-decision step so a new prompt can prevent an improper call.
    - Otherwise replay the final assistant step following a user or tool message.
    """
    msgs = trace.messages
    error_call_ids = {ev.tool_call_id for ev in trace.tool_events if ev.is_error and ev.tool_call_id}

    # 1) Post-error recovery step
    for idx in range(1, len(msgs)):
        prev, cur = msgs[idx - 1], msgs[idx]
        if cur.role == "assistant" and prev.role == "tool":
            prev_low = prev.content.lower()
            if (prev.tool_call_id in error_call_ids) or "timeout" in prev_low or "error" in prev_low or "503" in prev_low:
                return idx

    # 2) Action-decision step after a prior tool lookup (e.g., calling issue_refund after get_order)
    seen_tool = False
    for idx in range(1, len(msgs)):
        if msgs[idx - 1].role == "tool":
            seen_tool = True
        if (
            seen_tool
            and msgs[idx].role == "assistant"
            and msgs[idx - 1].role in ("user", "tool")
            and msgs[idx].tool_calls
        ):
            # Skip pure repeated lookup retries; prefer non-lookup action step
            call_names = {tc.name for tc in msgs[idx].tool_calls}
            if not all(_is_lookup_tool(n) for n in call_names):
                return idx

    # 3) Fallback: final assistant step following user or tool message
    last_replayable: int | None = None
    for idx in range(1, len(msgs)):
        if msgs[idx].role == "assistant" and msgs[idx - 1].role in ("user", "tool"):
            last_replayable = idx
    return last_replayable


def _derive_expected_from_policy(
    trace: CanonicalTrace,
    mode_ids: list[str],
    modes_by_id: dict[str, FailureMode],
    policy_text: str,
) -> tuple[str, str]:
    if not policy_text.strip():
        return "", "unspecified"

    lines = [ln.strip(" -*\t") for ln in policy_text.splitlines() if ln.strip()]
    if not lines:
        return "", "unspecified"

    # Match policy clauses relevant to the trace/modes, falling back to concise policy rules
    keywords: set[str] = set()
    for mid in mode_ids:
        m = modes_by_id.get(mid)
        if m:
            keywords.update(_normalize_text(f"{m.name} {m.description}").split())
    for ev in trace.effective_tool_events(redacted=True):
        keywords.add(ev.name.lower())
    keywords -= {"the", "and", "for", "with", "that", "this", "from", "was", "not", "tool", "order"}

    scored: list[tuple[int, str]] = []
    for ln in lines:
        ln_words = set(_normalize_text(ln).split())
        overlap = len(ln_words & keywords)
        scored.append((overlap, ln))
    scored.sort(key=lambda x: -x[0])

    selected = [ln for score, ln in scored if score > 0][:3]
    if not selected:
        selected = lines[:3]
    return " | ".join(selected), "policy"


_LOOKUP_PREFIXES = ("get_", "check_", "lookup_", "search_", "list_", "fetch_", "find_", "read_", "query_")
_GENERIC_EDGE_WORDS: tuple[str, ...] = ("timeout", "503", "retry", "unavailable", "rate limit")
# Explicit SnackOverflow demo profile: weather delays are the demo's documented edge case.
_DEMO_EDGE_WORDS: tuple[str, ...] = ("rain", "weather", "storm")


def _is_lookup_tool(name: str) -> bool:
    return name.lower().startswith(_LOOKUP_PREFIXES)


def _is_edge_trace(trace: CanonicalTrace) -> bool:
    msgs = trace.effective_messages(redacted=True)
    user_turns = sum(1 for m in msgs if m.role == "user")
    has_error = any(ev.is_error or ev.parse_error for ev in trace.effective_tool_events(redacted=True))
    low = " ".join(m.content.lower() for m in msgs)
    edge_words = _GENERIC_EDGE_WORDS + (_DEMO_EDGE_WORDS if "snackoverflow" in (trace.tags or []) else ())
    has_edge_context = any(k in low for k in edge_words)
    return has_error or user_turns >= 2 or has_edge_context or trace.metrics.total_latency_ms > 10000


def build_regression_set(
    traces: list[CanonicalTrace],
    modes: list[FailureMode],
    checks: ChecksFile,
    *,
    policy_text: str = "",
    policy_path: str | None = None,
    max_cases: int = 50,
    max_per_mode: int | None = None,
) -> RegressionSet:
    """Build a balanced, deduplicated, policy-backed RegressionSet.

    ``max_per_mode`` caps how many failure cases any one failure mode may
    contribute (default: 20% of ``max_cases``, at least 1), so one common mode
    cannot dominate the regression pass rate.
    """
    if max_per_mode is None:
        max_per_mode = max(1, math.ceil(max_cases * 0.2))
    if max_per_mode < 1:
        raise ValueError("max_per_mode must be at least 1")
    accepted = [m for m in modes if m.status == "accepted"]
    target_modes = accepted if accepted else [m for m in modes if m.status not in ("dropped", "merged")]
    modes_by_id = {m.mode_id: m for m in target_modes}

    trace_to_modes: dict[str, list[str]] = {}
    for m in target_modes:
        for tid in m.trace_ids:
            modes_for_trace = trace_to_modes.setdefault(tid, [])
            if m.mode_id not in modes_for_trace:
                modes_for_trace.append(m.mode_id)

    all_flagged_ids: set[str] = set()
    for m in modes:
        if m.status not in ("dropped", "merged"):
            all_flagged_ids.update(m.trace_ids)

    # Prioritize failing traces during deduplication so unique failure signatures aren't dropped
    ordered_traces = sorted(
        traces,
        key=lambda t: (
            0 if t.trace_id in trace_to_modes else (1 if _is_edge_trace(t) else 2),
            t.trace_id,
        ),
    )

    seen_sigs = set()
    deduped: list[CanonicalTrace] = []
    for tr in ordered_traces:
        # An identical question can have both a correct and a wrong completion.
        # Keep each recorded answer when the dataset supplies accepted references.
        raw_refs = tr.metadata.get("expected_answers")
        references = (
            json.dumps(raw_refs, sort_keys=True, default=str)
            if "expected_answers" in tr.metadata
            else None
        )
        sig = (
            _dedup_signature(tr),
            tuple(sorted(trace_to_modes.get(tr.trace_id, []))),
            references,
            _last_assistant_message(tr) if references is not None else None,
        )
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        deduped.append(tr)

    failure_pool: list[CanonicalTrace] = []
    edge_pool: list[CanonicalTrace] = []
    happy_pool: list[CanonicalTrace] = []

    for tr in deduped:
        if tr.trace_id in trace_to_modes:
            failure_pool.append(tr)
        else:
            det_hits = scan_trace_deterministic(tr)
            if tr.trace_id in all_flagged_ids or det_hits or _is_edge_trace(tr):
                edge_pool.append(tr)
            else:
                happy_pool.append(tr)

    selected: list[tuple[CanonicalTrace, str]] = []
    selected_ids: set[str] = set()
    mode_counts: dict[str, int] = {}

    def add_case(tr: CanonicalTrace, bucket: str) -> None:
        if tr.trace_id not in selected_ids and len(selected) < max_cases:
            selected.append((tr, bucket))
            selected_ids.add(tr.trace_id)
            for mid in trace_to_modes.get(tr.trace_id, []):
                mode_counts[mid] = mode_counts.get(mid, 0) + 1

    def mode_capped(tr: CanonicalTrace) -> bool:
        return any(mode_counts.get(mid, 0) >= max_per_mode for mid in trace_to_modes.get(tr.trace_id, []))

    # 1. Guarantee coverage of every target failure mode first (without breaching max_per_mode)
    traces_by_id = {t.trace_id: t for t in traces}
    for mode in target_modes:
        if len(selected) >= max_cases:
            break
        if mode_counts.get(mode.mode_id, 0) > 0:
            continue
        # Prefer deduped trace first, else fallback to raw trace for mode coverage
        pool_candidates = [
            t
            for t in failure_pool
            if mode.mode_id in trace_to_modes.get(t.trace_id, [])
            and t.trace_id not in selected_ids
            and not mode_capped(t)
        ]
        candidate = (
            min(pool_candidates, key=lambda t: len(trace_to_modes.get(t.trace_id, [])))
            if pool_candidates
            else None
        )
        if candidate is None:
            for tid in mode.trace_ids:
                tr_raw = traces_by_id.get(tid)
                if tr_raw is not None and tid not in selected_ids and not mode_capped(tr_raw):
                    candidate = tr_raw
                    break
        if candidate is not None:
            add_case(candidate, "failure")

    # 2. Fill remaining budget cleanly in balanced round-robin across happy, edge, failure
    f_idx = 0
    h_idx = 0
    e_idx = 0
    while len(selected) < max_cases and (
        f_idx < len(failure_pool) or h_idx < len(happy_pool) or e_idx < len(edge_pool)
    ):
        progressed = False
        if h_idx < len(happy_pool) and len(selected) < max_cases:
            add_case(happy_pool[h_idx], "happy")
            h_idx += 1
            progressed = True
        if e_idx < len(edge_pool) and len(selected) < max_cases:
            add_case(edge_pool[e_idx], "edge")
            e_idx += 1
            progressed = True
        while f_idx < len(failure_pool) and mode_capped(failure_pool[f_idx]):
            f_idx += 1
        if f_idx < len(failure_pool) and len(selected) < max_cases:
            add_case(failure_pool[f_idx], "failure")
            f_idx += 1
            progressed = True
        if not progressed:
            break

    universal_types = {
        "reference_match",
        "max_latency_ms",
        "max_tokens",
        "no_tool_errors",
        "claim_vs_outcome",
        "edit_without_verify",
        "near_duplicate_retry",
        "max_tool_retries",
        "tool_not_called_after",
        "arg_lte_tool_field",
    }
    universal_ids = {
        c.id
        for c in checks.checks
        if c.mode_id is None
        or c.type in universal_types
        # These guard a tool *if used*, including newly introduced calls. Keep
        # mandatory calls and final-answer schemas scoped to the original mode.
        or (
            c.type in ("json_schema", "arg_matches")
            and c.params.get("tool")
            and not c.params.get("required")
        )
        or (c.type == "tool_sequence" and not c.params.get("sequence_regex"))
        or (c.type == "regex" and c.params.get("pattern") in (r"\S", r"\S+"))
    }
    all_check_ids = [c.id for c in checks.checks]
    cases: list[RegressionCase] = []
    for idx, (tr, bucket) in enumerate(selected, start=1):
        mode_ids = trace_to_modes.get(tr.trace_id, [])
        mode_set = set(mode_ids)
        # Cases tied to failure modes run their modes' checks plus universal invariants.
        # Cases with no mode (happy paths) are guards against *any* new failure, so they
        # run every check.
        applicable = (
            [c.id for c in checks.checks if c.mode_id in mode_set or c.id in universal_ids]
            if mode_set
            else []
        ) or list(all_check_ids)
        expected_behavior, expected_source = _derive_expected_from_policy(
            tr, mode_ids, modes_by_id, policy_text
        )
        replay_idx = _compute_replay_step_index(tr)
        can_replay = bool(tr.capabilities.can_replay_step and replay_idx is not None)

        cases.append(
            RegressionCase(
                case_id=f"case_{idx:03d}",
                trace_id=tr.trace_id,
                bucket=bucket,  # type: ignore[arg-type]
                failure_mode_ids=mode_ids,
                applicable_check_ids=applicable,
                input_preview=_first_user_message(tr)[:240],
                prod_outcome_preview=_last_assistant_message(tr)[:240],
                expected_behavior=expected_behavior,
                expected_source=expected_source,  # type: ignore[arg-type]
                replay_step_index=replay_idx,
                can_replay_step=can_replay,
            )
        )

    return RegressionSet(version=1, policy_path=policy_path, cases=cases)
