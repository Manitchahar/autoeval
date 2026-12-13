"""Paired regression measurements. Do not average away a newly broken check."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Observation(BaseModel):
    model_config = ConfigDict(strict=True)
    case_id: str
    trace_id: str
    check_id: str
    passed: bool | None
    reason: str
    step_index: int | None = None
    flaky: bool = False

    @property
    def key(self) -> tuple[str, str, str]:
        return self.case_id, self.trace_id, self.check_id


class Change(Observation):
    status: Literal["fixed", "broke", "flaky", "inconclusive", "still_failing"]


class Comparison(BaseModel):
    cases: int
    comparisons: int
    changes: list[Change]
    unverified_checks: list[str] = Field(default_factory=list)

    def summary(self, limit: int = 5) -> dict:
        counts = {
            key: sum(c.status == key for c in self.changes)
            for key in ("fixed", "broke", "flaky", "inconclusive", "still_failing")
        }
        status = (
            "regression"
            if counts["broke"]
            else "inconclusive"
            if counts["flaky"] or counts["inconclusive"] or self.unverified_checks
            else "remaining_failures"
            if counts["still_failing"]
            else "passed"
        )
        return {
            "status": status,
            "cases": self.cases,
            "comparisons": self.comparisons,
            **counts,
            "unverified_checks": self.unverified_checks,
            "changes": [c.model_dump() for c in self.changes[:limit]],
            "omitted": max(0, len(self.changes) - limit),
        }

    def assert_no_regressions(self) -> None:
        result = self.summary()
        if result["status"] in ("regression", "inconclusive"):
            raise AssertionError(result)


class Measurement(BaseModel):
    suite: str
    observations: list[Observation]
    evidence: dict[str, dict] = Field(default_factory=dict)
    unverified_checks: list[str] = Field(default_factory=list)
    trials: int = 1

    def summary(self, limit: int = 5) -> dict:
        failures = [o for o in self.observations if o.passed is not True]
        return {
            "suite": self.suite,
            "unverified_checks": self.unverified_checks,
            "cases": len({o.case_id for o in self.observations}),
            "trials": self.trials,
            "comparisons": len(self.observations),
            "failed": sum(o.passed is False for o in failures),
            "inconclusive": sum(o.passed is None for o in failures),
            "failures": [o.model_dump() for o in failures[:limit]],
            "omitted": max(0, len(failures) - limit),
        }

    def compare(self, candidate: Measurement) -> Comparison:
        left = {o.key: o for o in self.observations}
        right = {o.key: o for o in candidate.observations}
        if (
            not left
            or self.suite != candidate.suite
            or left.keys() != right.keys()
            or len(left) != len(self.observations)
            or len(right) != len(candidate.observations)
        ):
            raise ValueError("Cannot compare different suites, missing cases or duplicate results.")
        changes = []
        order = ("broke", "flaky", "inconclusive", "still_failing", "fixed")
        for key, before in left.items():
            after = right[key]
            if after.flaky or before.flaky:
                status = "flaky"
            elif after.passed is None or before.passed is None:
                status = "inconclusive"
            elif before.passed and after.passed:
                continue
            elif after.passed:
                status = "fixed"
            else:
                status = "broke" if before.passed else "still_failing"
            changes.append(Change(**after.model_dump(), status=status))
        changes.sort(key=lambda c: order.index(c.status))
        return Comparison(
            cases=len({k[0] for k in left}),
            comparisons=len(left),
            changes=changes,
            unverified_checks=sorted(set(self.unverified_checks + candidate.unverified_checks)),
        )

    def save(self, root: Path, name: str) -> None:
        path = measurement_path(root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Never silently replace the reference, including on a concurrent run.
        with path.open("x", encoding="utf-8") as stream:
            json.dump(self.model_dump(), stream, ensure_ascii=False)


def measurement_path(root: Path, name: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", name):
        raise ValueError("Use a short run name without path separators.")
    return root / ".autoeval" / "measurements" / f"{name}.json"
