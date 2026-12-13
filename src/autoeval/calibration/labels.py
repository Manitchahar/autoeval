"""Read, append, and partition git-tracked human verdicts."""

from __future__ import annotations

import json
import os
import random
import threading
from collections import defaultdict
from collections.abc import Collection
from datetime import UTC
from pathlib import Path
from typing import Any

from autoeval.models import HumanLabel


def load_all_labels_raw(path: Path) -> list[HumanLabel]:
    """Return the complete append history in file order."""
    try:
        stream = path.open(encoding="utf-8-sig")
    except FileNotFoundError:
        return []

    labels = []
    with stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                labels.append(HumanLabel.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"Invalid label at {path}:{line_number}: {exc}") from exc
    return labels


def _latest_labels(labels: list[HumanLabel]) -> list[HumanLabel]:
    by_key: dict[tuple[str, str], HumanLabel] = {}
    order = {}
    for label in labels:
        key = (label.trace_id, label.check_id)
        timestamp = label.created_at
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=UTC)
        rank = (label.verdict != "skip", timestamp)
        if key not in order or rank >= order[key]:
            by_key[key] = label
            order[key] = rank
    return list(by_key.values())


def load_labels(path: Path, check_id: str | None = None) -> list[HumanLabel]:
    """Keep the latest scored verdict per trace and check, or the latest skip."""
    return _latest_labels([
        label for label in load_all_labels_raw(path)
        if check_id is None or label.check_id == check_id
    ])


def append_label(path: Path, label: HumanLabel) -> None:
    """Append one UTF-8 JSON line, serializing concurrent writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = (label.model_dump_json() + "\n").encode("utf-8")
    with path.open("a+b", buffering=0) as stream:
        if os.name == "nt":
            import msvcrt

            # A byte beyond EOF acts as a lock without blocking JSONL readers.
            stream.seek(1 << 40)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        size = stream.seek(0, os.SEEK_END)
        if size:
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                record = b"\n" + record
        if stream.write(record) != len(record):
            stream.truncate(size)
            raise OSError(f"Incomplete label append to {path}")


_SPLIT_STATE_LOCK = threading.Lock()


def load_split_state(path: Path) -> dict[str, Any]:
    """Read sticky Tune/Held-Out assignments: ``{check_id: {assignments, held_out_evaluations}}``."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"Invalid calibration split state in {path}")
    return data.get("checks", {})


def check_pins(state: dict[str, Any], check_id: str) -> dict[str, str]:
    return dict(state.get(check_id, {}).get("assignments", {}))


def check_example_trace_ids(check: Any) -> set[str]:
    """Return trace IDs embedded in ``check.examples`` as judge training evidence."""
    ids: set[str] = set()
    for example in getattr(check, "examples", None) or ():
        if isinstance(example, dict):
            trace_id = example.get("trace_id")
            if isinstance(trace_id, str) and trace_id.strip():
                ids.add(trace_id.strip())
    return ids


def record_split_use(
    path: Path,
    check_id: str,
    tune: list[HumanLabel],
    held_out: list[HumanLabel],
    *,
    tune_only_ids: Collection[str] | None = None,
) -> int:
    """Pin every trace this calibration used and count Held-Out evaluations.

    Returns how many times this check's Held-Out split has now been evaluated.
    """
    forced_tune = {tid.strip() for tid in (tune_only_ids or ()) if isinstance(tid, str) and tid.strip()}
    with _SPLIT_STATE_LOCK:
        state = load_split_state(path)
        entry = state.setdefault(check_id, {"assignments": {}, "held_out_evaluations": 0})
        assignments = entry.setdefault("assignments", {})
        for label in tune:
            # Tune is a one-way sink: training evidence can never cross into Held-Out.
            assignments[label.trace_id] = "tune"
        for tid in forced_tune:
            assignments[tid] = "tune"
        for label in held_out:
            if label.trace_id not in forced_tune:
                assignments.setdefault(label.trace_id, "held_out")
        if held_out:
            entry["held_out_evaluations"] = int(entry.get("held_out_evaluations", 0)) + 1
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_name(path.name + ".tmp")
        pending.write_text(
            json.dumps({"version": 1, "checks": state}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        pending.replace(path)
        return int(entry.get("held_out_evaluations", 0))


def split_tune_held_out(
    labels: list[HumanLabel],
    held_out_ratio: float = 0.5,
    seed: int = 42,
    pinned: dict[str, str] | None = None,
    tune_only_ids: Collection[str] | None = None,
) -> tuple[list[HumanLabel], list[HumanLabel]]:
    """Stratify by verdict while assigning every label on a trace to one split.

    ``pinned`` maps trace ids to ``"tune"`` or ``"held_out"``. Pinned traces keep
    their split so new labels cannot move a trace across the Tune/Held-Out wall;
    ``tune_only_ids`` (such as judge few-shot examples) are always forced into
    ``"tune"`` even when an existing pin says ``"held_out"``.
    """
    if not 0.0 <= held_out_ratio <= 1.0:
        raise ValueError("held_out_ratio must be between 0 and 1")
    effective_pins = dict(pinned or {})
    for tid in tune_only_ids or ():
        if isinstance(tid, str) and tid.strip():
            effective_pins[tid.strip()] = "tune"
    if effective_pins:
        return _split_with_pins(labels, held_out_ratio, seed, effective_pins)
    return _split_unpinned(labels, held_out_ratio, seed)


def _split_with_pins(
    labels: list[HumanLabel], held_out_ratio: float, seed: int, pinned: dict[str, str]
) -> tuple[list[HumanLabel], list[HumanLabel]]:
    scored = [label for label in _latest_labels(labels) if label.verdict != "skip"]
    trace_ids = {label.trace_id for label in scored}
    pinned_held = {tid for tid in trace_ids if pinned.get(tid) == "held_out"}
    pinned_tune = {tid for tid in trace_ids if pinned.get(tid) == "tune"}
    free = [label for label in scored if label.trace_id not in pinned_held | pinned_tune]
    free_ids = {label.trace_id for label in free}

    target = int(len(trace_ids) * held_out_ratio + 0.5)
    need = max(0, min(len(free_ids), target - len(pinned_held)))
    free_tune, free_held = (
        _split_unpinned(free, need / len(free_ids), seed) if free_ids else ([], [])
    )

    tune = [label for label in scored if label.trace_id in pinned_tune] + free_tune
    held_out = [label for label in scored if label.trace_id in pinned_held] + free_held
    order = {
        label.label_id: i
        for i, label in enumerate(
            sorted(scored, key=lambda lb: (lb.trace_id, lb.check_id, lb.label_id))
        )
    }
    return (
        sorted(tune, key=lambda lb: order[lb.label_id]),
        sorted(held_out, key=lambda lb: order[lb.label_id]),
    )


def _split_unpinned(
    labels: list[HumanLabel], held_out_ratio: float, seed: int
) -> tuple[list[HumanLabel], list[HumanLabel]]:

    by_trace: dict[str, list[HumanLabel]] = defaultdict(list)
    for label in _latest_labels(labels):
        if label.verdict != "skip":
            by_trace[label.trace_id].append(label)

    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for trace_id, trace_labels in sorted(by_trace.items()):
        verdicts = tuple(sorted({label.verdict for label in trace_labels}))
        strata[verdicts].append(trace_id)

    total = len(by_trace)
    target = int(total * held_out_ratio + 0.5)
    if total > 1 and 0.0 < held_out_ratio < 1.0:
        target = max(1, min(total - 1, target))

    groups = sorted(strata.values())
    rng = random.Random(seed)
    for group in groups:
        rng.shuffle(group)

    quotas = [len(group) * held_out_ratio for group in groups]
    splittable = sum(len(group) > 1 for group in groups)
    lower = [int(len(group) > 1 and target >= splittable) for group in groups]
    upper = [len(group) - int(len(group) > 1 and total - target >= splittable)
             for group in groups]
    counts = lower.copy()
    while sum(counts) < target:
        index = max(
            (i for i in range(len(groups)) if counts[i] < upper[i]),
            key=lambda i: quotas[i] - counts[i],
        )
        counts[index] += 1

    held_out_ids = {trace_id for group, count in zip(groups, counts) for trace_id in group[:count]}
    tune, held_out = [], []
    for trace_id, trace_labels in sorted(by_trace.items()):
        (held_out if trace_id in held_out_ids else tune).extend(trace_labels)
    return tune, held_out
