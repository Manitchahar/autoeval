"""Judge confusion metrics and bias-corrected production prevalence."""

from __future__ import annotations

import math
from typing import Any

from autoeval.models import HumanLabel, PassRateEstimate

_Z_95 = 1.959964


def _clamp(rate: float) -> float:
    return max(0.0, min(1.0, rate))


def wilson_interval(successes: int, n: int, z: float = _Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    if not math.isfinite(z) or z < 0:
        raise ValueError("z must be finite and nonnegative")
    if n == 0:
        return (0.0, 1.0)

    rate = successes / n
    z_squared = z**2
    scale = 1 + z_squared / n
    center = (rate + z_squared / (2 * n)) / scale
    margin = z * math.sqrt(rate * (1 - rate) / n + z_squared / (4 * n**2)) / scale
    return (
        0.0 if successes == 0 else _clamp(center - margin),
        1.0 if successes == n else _clamp(center + margin),
    )


def compute_judge_metrics(
    labels: list[HumanLabel], judge_verdicts: dict[str, bool]
) -> dict[str, Any]:
    """Treat failure as the positive class. A True judge verdict means pass."""
    tp = tn = fp = fn = 0
    disagreements = []
    for label in labels:
        if label.verdict == "skip" or label.trace_id not in judge_verdicts:
            continue
        human_passed = label.verdict == "pass"
        judge_passed = judge_verdicts[label.trace_id]
        if human_passed and judge_passed:
            tn += 1
        elif not human_passed and not judge_passed:
            tp += 1
        else:
            if human_passed:
                fp += 1
            else:
                fn += 1
            disagreements.append({
                "trace_id": label.trace_id,
                "human_verdict": label.verdict,
                "judge_verdict": "pass" if judge_passed else "fail",
                "note": label.note,
            })

    n_human_fail = tp + fn
    n_human_pass = tn + fp
    n_total = n_human_fail + n_human_pass
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "tpr": tp / n_human_fail if n_human_fail else None,
        "tpr_ci": wilson_interval(tp, n_human_fail),
        "tnr": tn / n_human_pass if n_human_pass else None,
        "tnr_ci": wilson_interval(tn, n_human_pass),
        "raw_agreement": (tp + tn) / n_total if n_total else None,
        "n_total": n_total,
        "n_human_fail": n_human_fail,
        "n_human_pass": n_human_pass,
        "disagreements": disagreements,
    }


def _proportion_variance(rate: float, n: int) -> float:
    # Add half a success and failure so observed 0% or 100% retain uncertainty.
    if n == 0:
        return 0.25
    smoothed = (rate * n + 0.5) / (n + 1)
    return smoothed * (1 - smoothed) / n


def estimate_pass_rate(
    raw_passes: int,
    n: int,
    *,
    tpr: float | None = None,
    tnr: float | None = None,
    cal_n_fail: int = 0,
    cal_n_pass: int = 0,
) -> PassRateEstimate:
    """Apply Rogan–Gladen correction with production and calibration uncertainty."""
    if not 0 <= raw_passes <= n or min(cal_n_fail, cal_n_pass) < 0:
        raise ValueError("Passes must be within the sample and counts must be nonnegative")
    if any(rate is not None and not 0 <= rate <= 1 for rate in (tpr, tnr)):
        raise ValueError("Calibration rates must be between 0 and 1")

    raw = raw_passes / n if n else 0.0
    if n == 0 or tpr is None or tnr is None or tpr + tnr <= 1.05:
        low, high = wilson_interval(raw_passes, n)
        return PassRateEstimate(
            raw_pass_rate=raw, corrected_pass_rate=raw, ci_low=low, ci_high=high,
            n_evaluated=n,
            warning="Uncalibrated judge: run autoeval calibrate for bias-corrected CI",
        )

    youden = tpr + tnr - 1.0
    corrected = raw if (tpr == 1.0 and tnr == 1.0) else _clamp((raw + tpr - 1.0) / youden)
    # Partial derivatives w.r.t. observed rate, TNR, and TPR, respectively.
    variance = (
        _proportion_variance(raw, n)
        + corrected**2 * _proportion_variance(tnr, cal_n_pass)
        + (1 - corrected)**2 * _proportion_variance(tpr, cal_n_fail)
    ) / youden**2
    margin = _Z_95 * math.sqrt(variance)
    return PassRateEstimate(
        raw_pass_rate=raw, corrected_pass_rate=corrected,
        ci_low=_clamp(corrected - margin), ci_high=_clamp(corrected + margin),
        n_evaluated=n, is_bias_corrected=True,
    )
