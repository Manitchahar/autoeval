"""Judge confusion metrics and bias-corrected production prevalence."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from fractions import Fraction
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
    labels: list[HumanLabel], judge_verdicts: dict[str, bool | None]
) -> dict[str, Any]:
    """Treat failure as the positive class. A True judge verdict means pass."""
    tp = tn = fp = fn = abstained = 0
    disagreements = []
    for label in labels:
        if label.verdict == "skip" or label.trace_id not in judge_verdicts:
            continue
        human_passed = label.verdict == "pass"
        judge_passed = judge_verdicts[label.trace_id]
        if judge_passed is None:
            abstained += 1
            continue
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
        "n_abstained": abstained,
        "n_human_fail": n_human_fail,
        "n_human_pass": n_human_pass,
        "disagreements": disagreements,
    }


def _proportion_variance(rate: float, n: int) -> float:
    # Add half a success and failure so observed 0% or 100% retain uncertainty.
    if n == 0:
        return 0.25
    smoothed = (rate * n + 0.5) / (n + 1)
    return smoothed * (1 - smoothed) / (n + 1)


def wilson_lower_bound(hits: int, n: int, z: float = _Z_95) -> float:
    """Lower bound of the Wilson score interval for a binomial proportion."""
    return wilson_interval(hits, n, z=z)[0]


def _wilson_lower_rate(rate: float, n: int, z: float) -> float:
    if n == 0 or rate == 0.0:
        return 0.0
    z_squared = z**2
    scale = 1.0 + z_squared / n
    center = (rate + z_squared / (2.0 * n)) / scale
    margin = z * math.sqrt(rate * (1.0 - rate) / n + z_squared / (4.0 * n**2)) / scale
    return _clamp(center - margin)


def required_labels_for_wilson(
    observed_rate: float,
    target_lower: float = 0.70,
    z: float = _Z_95,
) -> int:
    """Minimum label count n where the Wilson lower bound is >= target_lower."""
    if not math.isfinite(observed_rate) or not 0.0 <= observed_rate <= 1.0:
        raise ValueError("observed_rate must be between 0 and 1")
    if not math.isfinite(target_lower) or not 0.0 <= target_lower <= 1.0:
        raise ValueError("target_lower must be between 0 and 1")
    if not math.isfinite(z) or z < 0.0:
        raise ValueError("z must be finite and nonnegative")
    if target_lower == 0.0:
        return 1
    if z == 0.0:
        if observed_rate >= target_lower:
            return 1
        raise ValueError("observed_rate must be >= target_lower when z == 0")
    if target_lower >= 1.0 or observed_rate <= target_lower:
        raise ValueError("observed_rate must exceed target_lower (< 1.0) to reach target Wilson bound")

    # Invert the score test exactly for the supplied numbers. Near adjacent
    # floats, walking n one at a time across a rounded plateau can take 10**30
    # iterations, and squaring a tiny gap in floating point can underflow.
    p, t, critical = map(Fraction, (observed_rate, target_lower, z))
    return max(1, math.ceil(critical**2 * t * (1 - t) / (p - t) ** 2))


def estimate_pass_rate_ppi(
    human_y: Sequence[float | bool],
    judge_f_labeled: Sequence[float | bool],
    judge_f_unlabeled: Sequence[float | bool],
    propensities: Sequence[float] | None = None,
    z: float = _Z_95,
) -> dict[str, Any]:
    """Estimate pass rate via PPI++ or Active-PPI (Angelopoulos et al. 2023; Zrnic & Candes 2024)."""
    if not math.isfinite(z) or z < 0.0:
        raise ValueError("z must be finite and nonnegative")

    y = [float(v) for v in human_y]
    f_lab = [float(v) for v in judge_f_labeled]
    f_unlab = [float(v) for v in judge_f_unlabeled]
    n = len(y)
    n_unlabeled = len(f_unlab)
    if n == 0:
        raise ValueError("human_y must be non-empty")
    if len(f_lab) != n:
        raise ValueError("human_y and judge_f_labeled must have the same length")
    if any(not math.isfinite(v) for v in (*y, *f_lab, *f_unlab)):
        raise ValueError("Inputs must contain only finite numbers")

    if propensities is not None:
        props = [float(p) for p in propensities]
        if len(props) != n:
            raise ValueError("propensities must match human_y length")
        if any(not math.isfinite(p) or p <= 0.0 or p > 1.0 for p in props):
            raise ValueError("propensities must be finite and in (0, 1]")
        n_clipped = sum(1 for p in props if p < 0.1)
        clipped = [max(0.1, p) for p in props]
        weights = [1.0 / p for p in clipped]
        w_sum = sum(weights)
        alpha = [w / w_sum for w in weights]
        method = "active_ppi"
    else:
        alpha = [1.0 / n] * n
        method = "ppi++"
        n_clipped = 0

    y_mean = sum(a * yi for a, yi in zip(alpha, y))
    f_lab_mean = sum(a * fi for a, fi in zip(alpha, f_lab))
    var_f_lab = sum(a * (fi - f_lab_mean) ** 2 for a, fi in zip(alpha, f_lab))
    cov_yf = sum(a * (yi - y_mean) * (fi - f_lab_mean) for a, yi, fi in zip(alpha, y, f_lab))

    if n_unlabeled > 0:
        f_unlab_mean = sum(f_unlab) / n_unlabeled
        if n_unlabeled > 1:
            var_f_unlab = sum((fi - f_unlab_mean) ** 2 for fi in f_unlab) / (n_unlabeled - 1)
        elif n > 1:
            var_f_unlab = var_f_lab * n / (n - 1)
        else:
            var_f_unlab = 0.0
    else:
        f_unlab_mean = 0.0
        var_f_unlab = 0.0

    if n_unlabeled == 0 or n < 2 or var_f_lab <= 1e-15:
        lambda_hat = 0.0
    else:
        lambda_hat = cov_yf / ((1.0 + n / n_unlabeled) * var_f_lab)

    rectifier = [yi - lambda_hat * fi for yi, fi in zip(y, f_lab)]
    rect_mean = sum(a * ri for a, ri in zip(alpha, rectifier))
    raw_estimate = (lambda_hat * f_unlab_mean + rect_mean) if n_unlabeled > 0 else y_mean

    if n > 1:
        se_rect_sq = (
            sum((a**2) * ((ri - rect_mean) ** 2) for a, ri in zip(alpha, rectifier))
            * (n / (n - 1))
        )
    else:
        se_rect_sq = 0.0
    if se_rect_sq <= 0.0:
        # One label, or labels that all agree, carry no variance estimate of their own.
        # Fall back to the smoothed binomial variance so the CI is never zero-width.
        se_rect_sq = _proportion_variance(_clamp(y_mean), n)
    se_unlab_sq = (
        (lambda_hat**2) * (var_f_unlab / n_unlabeled)
        if (n_unlabeled > 0 and lambda_hat != 0.0)
        else 0.0
    )
    se = math.sqrt(max(0.0, se_rect_sq + se_unlab_sq))
    estimate = _clamp(raw_estimate)
    return {
        "estimate": estimate,
        "ci_low": _clamp(estimate - z * se),
        "ci_high": _clamp(estimate + z * se),
        "se": se,
        "lambda_hat": lambda_hat,
        "n_labeled": n,
        "n_unlabeled": n_unlabeled,
        "method": method,
        "n_propensities_clipped": n_clipped,
    }


def exact_mcnemar_p_value(fixed: int, broke: int) -> float:
    """Two-sided exact McNemar p-value from discordant case counts."""
    if fixed < 0 or broke < 0:
        raise ValueError("Discordant counts must be nonnegative")
    n = fixed + broke
    if n == 0:
        return 1.0
    k = min(fixed, broke)
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** (n - 1))
    else:
        log_2_pow = (n - 1) * math.log(2.0)
        log_fact_n = math.lgamma(n + 1)
        tail = sum(
            math.exp(log_fact_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_2_pow)
            for i in range(k + 1)
        )
    # The exact tail is positive for every finite n. Saturate at the least
    # positive float when even the largest term underflows.
    return max(math.ulp(0.0), min(1.0, tail))


def _percentile(sorted_vals: list[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    a, b = sorted_vals[lo], sorted_vals[hi]
    # a*(1-f) + b*f can round outside [a, b] (even when a == b), which let a
    # bootstrap CI come out with low > high. a + (b-a)*f is exact for a == b,
    # and clamping keeps the result inside its bracket, so it is monotone in q.
    return min(b, max(a, a + (b - a) * frac))


def cluster_bootstrap_delta_ci(
    case_deltas: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Nonparametric bootstrap 95% CI over case-level deltas using pure stdlib."""
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    deltas = [float(x) for x in case_deltas]
    if any(not math.isfinite(x) for x in deltas):
        raise ValueError("case_deltas must contain only finite numbers")
    n = len(deltas)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean_delta = sum(deltas) / n
    if n == 1:
        return (mean_delta, mean_delta, mean_delta)

    rng = random.Random(seed)
    boot_means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(n_boot))
    return (mean_delta, _percentile(boot_means, 0.025), _percentile(boot_means, 0.975))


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
