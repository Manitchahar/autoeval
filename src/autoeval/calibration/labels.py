"""Read, append, and partition git-tracked human verdicts."""

from __future__ import annotations

import os
import random
from collections import defaultdict
from datetime import UTC
from pathlib import Path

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


def split_tune_held_out(
    labels: list[HumanLabel], held_out_ratio: float = 0.5, seed: int = 42
) -> tuple[list[HumanLabel], list[HumanLabel]]:
    """Stratify by verdict while assigning every label on a trace to one split."""
    if not 0.0 <= held_out_ratio <= 1.0:
        raise ValueError("held_out_ratio must be between 0 and 1")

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
