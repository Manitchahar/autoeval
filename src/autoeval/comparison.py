"""Paired regression measurements. Do not average away a newly broken check."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from autoeval.calibration.stats import cluster_bootstrap_delta_ci, exact_mcnemar_p_value


class Observation(BaseModel):
    model_config = ConfigDict(strict=True)
    case_id: str
    trace_id: str
    check_id: str
    passed: bool | None
    reason: str
    step_index: int | None = None
    flaky: bool = False
    trial_passes: list[bool] = Field(default_factory=list)

    @property
    def key(self) -> tuple[str, str, str]:
        return self.case_id, self.trace_id, self.check_id


def _group_by_case(observations: list[Observation]) -> dict[str, list[Observation]]:
    by_case: dict[str, list[Observation]] = {}
    for obs in observations:
        by_case.setdefault(obs.case_id, []).append(obs)
    return by_case


def _case_pass_at_k(obs_list: list[Observation]) -> bool:
    """pass@k for a case: some single trial passed every check (exists t, forall c)."""
    if any(o.passed is None and not o.flaky for o in obs_list):
        return False
    lengths = {len(o.trial_passes) for o in obs_list}
    if len(lengths) == 1 and 0 not in lengths:
        k = lengths.pop()
        return any(all(o.trial_passes[t] for o in obs_list) for t in range(k))
    # Legacy runs have no trial alignment. Only unanimous passes are conclusive.
    return all(o.passed is True for o in obs_list)


def _obs_pass_pow_k(obs: Observation) -> bool:
    if obs.passed is None and not obs.flaky:
        return False
    if obs.trial_passes:
        return all(obs.trial_passes)
    return obs.passed is True


class Change(Observation):
    status: Literal["fixed", "broke", "flaky", "inconclusive", "still_failing"]


class Comparison(BaseModel):
    cases: int
    comparisons: int
    changes: list[Change]
    unverified_checks: list[str] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)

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

    def compact(self, limit: int = 5) -> dict[str, Any]:
        """Bounded comparison summary exposing paired statistical metrics."""
        data = self.summary(limit=limit)
        data["stats"] = dict(self.stats)
        return data

    def assert_no_regressions(self) -> None:
        result = self.summary()
        if result["status"] in ("regression", "inconclusive"):
            raise AssertionError(result)


class Measurement(BaseModel):
    suite: str
    observations: list[Observation]
    evidence: dict[str, dict] = Field(default_factory=dict)
    unverified_checks: list[str] = Field(default_factory=list)
    trials: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _validate_trial_evidence(self) -> Measurement:
        for row in self.observations:
            votes = row.trial_passes
            if row.flaky and row.passed is not None:
                raise ValueError("A flaky result cannot have a definite verdict.")
            if not votes:  # Older measurements only stored the aggregate.
                continue
            if len(votes) != self.trials:
                raise ValueError("Trial count differs from the saved check evidence.")
            if row.passed is not None and any(v != row.passed for v in votes):
                raise ValueError("Saved verdict contradicts the trial results.")
            if row.flaky and len(set(votes)) == 1:
                raise ValueError("Flaky checks require disagreeing trials.")
        return self

    @property
    def pass_at_k(self) -> float:
        """Fraction of cases where every check passed in at least one trial."""
        if not self.observations:
            return 0.0
        by_case = _group_by_case(self.observations)
        passed = sum(1 for obs_list in by_case.values() if _case_pass_at_k(obs_list))
        return passed / len(by_case)

    @property
    def pass_pow_k(self) -> float:
        """Fraction of cases where every check passed across all trials (tau-bench pass^k)."""
        if not self.observations:
            return 0.0
        by_case = _group_by_case(self.observations)
        passed = sum(
            1 for obs_list in by_case.values() if all(_obs_pass_pow_k(o) for o in obs_list)
        )
        return passed / len(by_case)

    @property
    def flaky_rate(self) -> float:
        """Fraction of cases with at least one flaky observation."""
        if not self.observations:
            return 0.0
        by_case = _group_by_case(self.observations)
        flaky = sum(1 for obs_list in by_case.values() if any(o.flaky for o in obs_list))
        return flaky / len(by_case)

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
            raise ValueError(
                "Cannot compare different suites, missing cases or duplicate results. "
                "If the baseline was saved by an older AutoEval version, re-run it with this "
                "version so both runs score the same (case, check) pairs."
            )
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

        left_by_case = _group_by_case(self.observations)
        right_by_case = _group_by_case(candidate.observations)
        case_fixed = 0
        case_broke = 0
        case_deltas: list[float] = []
        for case_id in sorted(left_by_case):
            base_obs = left_by_case[case_id]
            cand_obs = right_by_case[case_id]
            base_ok = all(_obs_pass_pow_k(o) for o in base_obs)
            cand_ok = all(_obs_pass_pow_k(o) for o in cand_obs)
            base_inconclusive = any(o.passed is None and not o.flaky for o in base_obs)
            cand_inconclusive = any(o.passed is None and not o.flaky for o in cand_obs)
            # Inconclusive cases carry no evidence either way: keep them out of both the
            # McNemar counts and the bootstrap deltas so the two statistics agree.
            if not base_inconclusive and not cand_inconclusive:
                case_deltas.append(float(cand_ok) - float(base_ok))
                if not base_ok and cand_ok:
                    case_fixed += 1
                elif base_ok and not cand_ok:
                    case_broke += 1

        case_delta, cluster_ci_low, cluster_ci_high = cluster_bootstrap_delta_ci(case_deltas)
        stats = {
            "mcnemar_p_value": exact_mcnemar_p_value(case_fixed, case_broke),
            "case_delta": case_delta,
            "cluster_ci_low": cluster_ci_low,
            "cluster_ci_high": cluster_ci_high,
            "baseline_pass_pow_k": self.pass_pow_k,
            "candidate_pass_pow_k": candidate.pass_pow_k,
            "baseline_pass_at_k": self.pass_at_k,
            "candidate_pass_at_k": candidate.pass_at_k,
            "baseline_flaky_rate": self.flaky_rate,
            "candidate_flaky_rate": candidate.flaky_rate,
        }

        return Comparison(
            cases=len({k[0] for k in left}),
            comparisons=len(left),
            changes=changes,
            unverified_checks=sorted(set(self.unverified_checks + candidate.unverified_checks)),
            stats=stats,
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
