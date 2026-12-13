"""Evaluation runner strictly separating Prod Random Sample and Regression Set."""

from __future__ import annotations

import random
from typing import Any
from uuid import uuid4

from autoeval.calibration.stats import estimate_pass_rate
from autoeval.evaluators.judge import evaluate_llm_judge
from autoeval.evaluators.primitives import evaluate_primitive
from autoeval.llm import LLMClient
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    CheckVerdict,
    EvalRunSummary,
    PassRateEstimate,
    RegressionSet,
)
from autoeval.store import AutoEvalStore


def evaluate_trace(
    trace: CanonicalTrace,
    checks: list[CheckSpec],
    llm_client: LLMClient,
) -> list[CheckVerdict]:
    """Execute all checks against a single trace."""
    verdicts: list[CheckVerdict] = []
    for check in checks:
        if check.type == "llm_judge":
            verdicts.append(evaluate_llm_judge(check, trace, llm_client))
        else:
            verdicts.append(evaluate_primitive(check, trace))
    return verdicts


def _compute_prod_pass_rate(
    raw_pass_count: int,
    n_evaluated: int,
    checks: list[CheckSpec],
) -> PassRateEstimate:
    if n_evaluated == 0:
        return PassRateEstimate(
            raw_pass_rate=0.0,
            corrected_pass_rate=0.0,
            ci_low=0.0,
            ci_high=0.0,
            n_evaluated=0,
            is_bias_corrected=False,
            warning="No production traces evaluated.",
        )

    judge_checks = [c for c in checks if c.type == "llm_judge"]
    calibrated_judges = [
        c
        for c in judge_checks
        if c.calibration.held_out_tpr is not None and c.calibration.held_out_tnr is not None
    ]

    # Rogan-Gladen correction applies directly to a single calibrated LLM judge.
    if len(checks) == 1 and len(calibrated_judges) == 1:
        cal = calibrated_judges[0].calibration
        if cal.held_out_n_fail == 0 and cal.held_out_n_pass == 0 and cal.held_out_n > 0:
            cal_fail = cal.held_out_n // 2
            cal_pass = cal.held_out_n - cal_fail
        else:
            cal_fail = cal.held_out_n_fail
            cal_pass = cal.held_out_n_pass
        return estimate_pass_rate(
            raw_pass_count,
            n_evaluated,
            tpr=cal.held_out_tpr,
            tnr=cal.held_out_tnr,
            cal_n_fail=cal_fail,
            cal_n_pass=cal_pass,
        )

    # For pure deterministic suites or multi-check composites, report honest Wilson 95% CI.
    est = estimate_pass_rate(raw_pass_count, n_evaluated)
    if not judge_checks:
        est.warning = None
    elif len(calibrated_judges) == len(judge_checks):
        est.warning = "Composite multi-check pass rate shown with Wilson 95% CI (calibrate individual judges for per-check Rogan-Gladen)."
    return est


def validate_suite(checks: ChecksFile, regression: RegressionSet | None,
                   traces: dict[str, CanonicalTrace], *, require_cases: bool = False) -> None:
    """Check the entire denominator before calling a judge or writing back any scores."""
    ids = {c.id for c in checks.checks}
    if not ids or len(ids) != len(checks.checks) or any(not key.strip() for key in ids):
        raise ValueError("Provide at least one check and unique nonempty check IDs.")
    cases = regression.cases if regression else []
    if require_cases and not cases:
        raise ValueError("A regression gate requires at least one regression case.")
    for field in ("case_id", "trace_id"):
        keys = {getattr(case, field) for case in cases}
        if len(keys) != len(cases) or any(not key.strip() for key in keys):
            raise ValueError(f"Duplicate or empty {field} in regression set.")
    missing = {case.trace_id for case in cases} - traces.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)}/{len(cases)} regression traces. Import the original data.")
    for case in cases:
        if set(case.applicable_check_ids) - ids:
            raise ValueError(f"Unknown check reference in case {case.case_id}. Regenerate the suite.")


def run_evals(
    store: AutoEvalStore,
    checks_file: ChecksFile,
    regression_set: RegressionSet | None,
    llm_client: LLMClient,
    *,
    prod_sample_size: int = 50,
    seed: int = 42,
    write_back_fn: Any | None = None,
) -> EvalRunSummary:
    """Evaluate checks on strictly separated Pool 1 (Prod Sample) and Pool 2 (Regression Set)."""
    all_traces = store.list_traces()
    traces_by_id: dict[str, CanonicalTrace] = {t.trace_id: t for t in all_traces}
    checks = checks_file.checks
    validate_suite(checks_file, regression_set, traces_by_id)
    if not (regression_set and regression_set.cases) and (not all_traces or prod_sample_size <= 0):
        raise ValueError("No traces to evaluate. Import traces or select a nonempty sample.")

    # Pool 1: Production Random Sample
    rng = random.Random(seed)
    sorted_traces = sorted(all_traces, key=lambda t: t.trace_id)
    if prod_sample_size > 0 and sorted_traces:
        k = min(prod_sample_size, len(sorted_traces))
        prod_sample = rng.sample(sorted_traces, k)
    else:
        prod_sample = []

    prod_passed_count = 0
    all_verdicts: list[CheckVerdict] = []
    # A trace can land in both pools; judge it once and count its verdicts once so
    # per-check rates and write-back never double-count the overlap.
    verdict_cache: dict[str, list[CheckVerdict]] = {}

    def _verdicts_for(trace: CanonicalTrace) -> list[CheckVerdict]:
        cached = verdict_cache.get(trace.trace_id)
        if cached is None:
            cached = evaluate_trace(trace, checks, llm_client)
            verdict_cache[trace.trace_id] = cached
            all_verdicts.extend(cached)
        return cached

    for tr in prod_sample:
        tr_verdicts = _verdicts_for(tr)
        if all(v.passed for v in tr_verdicts):
            prod_passed_count += 1

    prod_pass_rate = _compute_prod_pass_rate(prod_passed_count, len(prod_sample), checks)

    # Pool 2: Regression Set (strictly separate from Pool 1!)
    reg_n = 0
    reg_passed = 0
    if regression_set is not None:
        for case in regression_set.cases:
            tr = traces_by_id[case.trace_id]
            reg_n += 1
            tr_verdicts = _verdicts_for(tr)
            if all(v.passed for v in tr_verdicts):
                reg_passed += 1

    reg_pass_rate = round(reg_passed / reg_n, 4) if reg_n > 0 else 0.0

    # Per-check pass rates across evaluated verdicts
    check_totals: dict[str, int] = {c.id: 0 for c in checks}
    check_passes: dict[str, int] = {c.id: 0 for c in checks}
    for v in all_verdicts:
        check_totals[v.check_id] = check_totals.get(v.check_id, 0) + 1
        if v.passed:
            check_passes[v.check_id] = check_passes.get(v.check_id, 0) + 1
    per_check_pass_rates = {
        cid: round(check_passes[cid] / total, 4) if total > 0 else 0.0
        for cid, total in check_totals.items()
    }

    written_back = 0
    if write_back_fn is not None:
        wb_res = write_back_fn(all_verdicts, traces_by_id)
        written_back = int(wb_res) if isinstance(wb_res, int) else len(all_verdicts)

    summary = EvalRunSummary(
        run_id=f"run_{uuid4().hex[:10]}",
        prod_sample_n=len(prod_sample),
        prod_pass_rate=prod_pass_rate,
        regression_n=reg_n,
        regression_passed=reg_passed,
        regression_pass_rate=reg_pass_rate,
        per_check_pass_rates=per_check_pass_rates,
        verdicts=all_verdicts,
        written_back_count=written_back,
    )
    store.save_eval_run(summary)
    return summary
