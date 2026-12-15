"""Property tests for calibration statistics, splits and apply guards.

Each test names what it *tests* (Hypothesis search for counterexamples). Where a
docstring says "Proof", the invariant also holds mathematically for real
arithmetic; the test then checks that the floating-point code keeps it.
Ledger IDs refer to the commits whose bugs a property pins down.
"""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import Phase, example, given, settings
from hypothesis import strategies as st

from autoeval.calibration.labels import (
    _latest_labels,
    check_pins,
    load_split_state,
    record_split_use,
    split_tune_held_out,
)
from autoeval.calibration.optimizer import (
    CalibrationPreview,
    apply_calibration,
    check_examples_hash,
)
from autoeval.calibration.stats import (
    _wilson_lower_rate,
    cluster_bootstrap_delta_ci,
    compute_judge_metrics,
    estimate_pass_rate_ppi,
    exact_mcnemar_p_value,
    required_labels_for_wilson,
    wilson_interval,
)
from autoeval.generator.checks import load_checks, save_checks
from autoeval.models import ChecksFile, CheckSpec, HumanLabel

FAST = settings(phases=tuple(p for p in Phase if p != Phase.explain), deadline=None)
IO = settings(FAST, max_examples=30)
EPOCH = datetime(2025, 1, 1, tzinfo=UTC)
Z = 1.959964
VERDICTS = st.sampled_from(("pass", "fail", "skip"))


def _label(i: int, trace: int, verdict: str, *, check: str = "c", seconds: int | None = None) -> HumanLabel:
    return HumanLabel(
        label_id=f"l{i}", trace_id=f"t{trace}", check_id=check, verdict=verdict,
        created_at=EPOCH + timedelta(seconds=i if seconds is None else seconds),
    )


# --------------------------------------------------------------------------- Wilson


@FAST
@given(st.floats(min_value=0.0, max_value=0.9999999, exclude_min=True))
@example(0.70)
@example(math.ulp(0.0))
def test_adjacent_rates_need_the_exact_minimum_even_when_the_squared_gap_underflows(target):
    rate = math.nextafter(target, 1.0)
    n = required_labels_for_wilson(rate, target, Z)
    t = Fraction(target)
    delta_squared = (Fraction(rate) - t) ** 2
    assert (n - 1) * delta_squared < Fraction(Z) ** 2 * t * (1 - t) <= n * delta_squared


@FAST
@given(st.integers(0, 400).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))),
       st.floats(0, 4), st.floats(0, 4))
def test_wilson_interval_contains_rate_and_nests_in_z(counts, z1, z2):
    """Proof: the Wilson set is {p : (p̂-p)^2 <= z^2 p(1-p)/n}. p = p̂ makes the
    left side 0, so p̂ is inside; raising z only enlarges the set, so intervals
    nest. Successes 0 / n pin the bound to 0 / 1 (the root is exactly p̂)."""
    s, n = counts
    lo1, hi1 = wilson_interval(s, n, min(z1, z2))
    lo2, hi2 = wilson_interval(s, n, max(z1, z2))
    assert 0.0 <= lo2 <= lo1 <= hi1 <= hi2 <= 1.0
    if n:
        assert lo1 <= s / n <= hi1
        assert s != 0 or lo1 == 0.0
        assert s != n or hi1 == 1.0


@FAST
@given(st.floats(0.02, 1.0), st.floats(0.01, 0.97), st.floats(0.5, 3.0))
@example(0.02, 0.01, 3.0)
def test_required_labels_is_minimal_and_matches_closed_form(rate, target, z):
    """Proof: by score-test inversion, target t <= LB(n) iff r - t >= z*sqrt(t(1-t)/n)
    (for r > t), i.e. n >= z^2 t(1-t)/(r-t)^2 =: n*. The feasible set is upward
    closed, so the answer is ceil(n*) (floor 1). Test: LB(n) >= t, LB(n-1) < t,
    and agreement with ceil(n*) up to one step of float rounding at the boundary."""
    if rate - target < 0.01:
        return
    n = required_labels_for_wilson(rate, target, z)
    # The computed float bound can round below the threshold by one ulp.
    # Check exact minimality using the score inequality, even at equality.
    t = Fraction(target)
    gap = (Fraction(rate) - t) ** 2
    assert (n - 1) * gap < Fraction(z) ** 2 * t * (1 - t) <= n * gap
    assert _wilson_lower_rate(rate, n, z) >= target - 1e-15
    assert abs(n - max(1, math.ceil(z * z * target * (1 - target) / (rate - target) ** 2))) <= 1
    assert all(_wilson_lower_rate(rate, m, z) >= target for m in (n + 1, n + 7, 2 * n))


# --------------------------------------------------------------------------- Judge metrics


@FAST
@given(
    st.lists(st.tuples(st.integers(0, 15), VERDICTS), max_size=30),
    st.dictionaries(st.integers(0, 15).map(lambda i: f"t{i}"),
                    st.sampled_from((True, False, None)), max_size=16),
    st.randoms(use_true_random=False),
)
def test_judge_metrics_conserve_counts_and_never_score_abstentions(rows, verdicts, rnd):
    """Ledger 97da233/cbb15a2 (abstention fail-open). Tests: every non-skip label
    with a verdict lands in exactly one of tp/tn/fp/fn/abstained; abstentions never
    count toward agreement; disagreements are exactly fp+fn; counts are
    permutation-invariant; each rate lies in its Wilson CI."""
    labels = [_label(i, t, v) for i, (t, v) in enumerate(rows)]
    m = compute_judge_metrics(labels, verdicts)
    considered = [lb for lb in labels if lb.verdict != "skip" and lb.trace_id in verdicts]
    abst = sum(verdicts[lb.trace_id] is None for lb in considered)
    assert m["tp"] + m["tn"] + m["fp"] + m["fn"] + m["n_abstained"] == len(considered)
    assert m["n_abstained"] == abst and m["n_total"] == len(considered) - abst
    agree = sum(verdicts[lb.trace_id] is (lb.verdict == "pass") for lb in considered)
    assert m["tp"] + m["tn"] == agree
    assert len(m["disagreements"]) == m["fp"] + m["fn"]
    for rate, ci in (("tpr", "tpr_ci"), ("tnr", "tnr_ci")):
        if m[rate] is not None:
            assert m[ci][0] <= m[rate] <= m[ci][1]
    shuffled = labels[:]
    rnd.shuffle(shuffled)
    m2 = compute_judge_metrics(shuffled, verdicts)
    assert {k: m2[k] for k in ("tp", "tn", "fp", "fn", "n_abstained")} == {
        k: m[k] for k in ("tp", "tn", "fp", "fn", "n_abstained")
    }


# --------------------------------------------------------------------------- PPI

UNIT = st.floats(0, 1, allow_nan=False)


@st.composite
def _ppi_inputs(draw):
    n = draw(st.integers(1, 25))
    y = draw(st.lists(st.sampled_from((0.0, 1.0)), min_size=n, max_size=n))
    f = draw(st.lists(UNIT, min_size=n, max_size=n))
    u = draw(st.lists(UNIT, max_size=40))
    return y, f, u


@FAST
@given(_ppi_inputs(), st.floats(0.25, 4.0) | st.floats(-4.0, -0.25), st.floats(-3, 3),
       st.floats(0.1, 3.0), st.randoms(use_true_random=False))
def test_ppi_is_affine_invariant_permutation_invariant_and_ci_contains_estimate(
    data, scale, shift, z, rnd
):
    """Proof (affine invariance): with f' = a f + b, Var' = a^2 Var and Cov' = a Cov,
    so lambda' = lambda / a and lambda' f' = lambda f + lambda b / a. The b/a terms
    cancel between lambda' mean(f'_U) and mean(y - lambda' f'_L), and the rectifier
    shifts by a constant, so estimate and SE are unchanged. A judge score's units
    cannot move the PPI estimate. Tests: that, permutation invariance, and a
    non-degenerate CI around the estimate (se > 0 by the smoothed-variance floor)."""
    y, f, u = data
    base = estimate_pass_rate_ppi(y, f, u, z=z)
    var_f = sum((x - sum(f) / len(f)) ** 2 for x in f) / len(f)
    assert base["se"] > 0
    assert base["ci_low"] <= base["estimate"] <= base["ci_high"]
    assert base["ci_low"] < base["ci_high"]
    if not u or len(y) < 2:
        assert base["lambda_hat"] == 0.0
        assert base["estimate"] == pytest.approx(sum(y) / len(y))
    if var_f > 1e-6:
        moved = estimate_pass_rate_ppi(
            y, [scale * x + shift for x in f], [scale * x + shift for x in u], z=z
        )
        assert moved["estimate"] == pytest.approx(base["estimate"], abs=1e-9)
        assert moved["se"] == pytest.approx(base["se"], rel=1e-7, abs=1e-12)
    pairs = list(zip(y, f))
    rnd.shuffle(pairs)
    perm = estimate_pass_rate_ppi([p[0] for p in pairs], [p[1] for p in pairs], u[::-1], z=z)
    assert perm["estimate"] == pytest.approx(base["estimate"], abs=1e-12)
    assert perm["se"] == pytest.approx(base["se"], rel=1e-9, abs=1e-15)


@FAST
@given(_ppi_inputs(), st.floats(0.1, 1.0))
def test_active_ppi_with_uniform_propensities_equals_ppi_plus_plus(data, p):
    """Proof: equal propensities give weights w_i = 1/p, so alpha_i = 1/n and every
    weighted moment equals the unweighted one; with p >= 0.1 nothing is clipped."""
    y, f, u = data
    plain = estimate_pass_rate_ppi(y, f, u)
    active = estimate_pass_rate_ppi(y, f, u, propensities=[p] * len(y))
    assert active["method"] == "active_ppi" and active["n_propensities_clipped"] == 0
    for key in ("estimate", "se", "lambda_hat"):
        assert active[key] == pytest.approx(plain[key], rel=1e-9, abs=1e-12)


# --------------------------------------------------------------------------- McNemar


@FAST
@given(st.integers(0, 1100), st.integers(0, 1100))
@example(1001, 0)
@example(0, 1076)
@example(600, 401)
@example(500, 500)
def test_exact_mcnemar_matches_rational_binomial_tail_on_both_branches(fixed, broke):
    """Proof: under H0 discordant pairs are Bin(n, 1/2); the two-sided exact p is
    min(1, 2 P(X <= min(b, c))). Compared against exact rational arithmetic, which
    covers the n > 1000 lgamma branch. Also symmetric, in (0, 1], and an extra
    'fixed' case on the majority side never increases p."""
    n = fixed + broke
    p = exact_mcnemar_p_value(fixed, broke)
    assert p == exact_mcnemar_p_value(broke, fixed)
    assert 0.0 < p <= 1.0
    if n:
        k = min(fixed, broke)
        exact = min(Fraction(1), Fraction(sum(math.comb(n, i) for i in range(k + 1)), 2 ** (n - 1)))
        assert p == pytest.approx(float(exact), rel=1e-9, abs=1e-300)
    if fixed >= broke:
        assert exact_mcnemar_p_value(fixed + 1, broke) <= p * (1 + 1e-12)


# --------------------------------------------------------------------------- Bootstrap

DELTAS = st.lists(st.floats(-1e3, 1e3, allow_nan=False), min_size=1, max_size=12)


@FAST
@given(DELTAS, st.integers(1, 60), st.integers(0, 2**32))
@example([0.1, 0.1], 4, 42)  # counterexample: lo=0.10000000000000002 > hi=0.1 before the fix
@example([123.456] * 3, 3, 42)
def test_bootstrap_ci_is_ordered_bounded_and_exact_for_constant_deltas(deltas, n_boot, seed):
    """Fixed bug (found here): _percentile interpolated a*(1-f)+b*f, which rounds
    outside [a, b] even when a == b, so constant deltas gave low > high. Proof of
    the fix: a + (b-a)f clamped to [a, b] is monotone in q and exact when a == b,
    hence min <= low <= high <= max, and constant deltas give a point interval."""
    mean, lo, hi = cluster_bootstrap_delta_ci(deltas, n_boot=n_boot, seed=seed)
    assert min(deltas) <= lo <= hi <= max(deltas)
    assert cluster_bootstrap_delta_ci(deltas, n_boot=n_boot, seed=seed) == (mean, lo, hi)
    if len(set(deltas)) == 1:
        assert lo == hi == mean


@FAST
@given(DELTAS, st.floats(-100, 100), st.integers(2, 40))
def test_bootstrap_is_translation_equivariant(deltas, shift, n_boot):
    """Proof: rng.choices draws indices independently of values, so with a fixed
    seed each bootstrap mean shifts by exactly c in real arithmetic."""
    base = cluster_bootstrap_delta_ci(deltas, n_boot=n_boot, seed=7)
    moved = cluster_bootstrap_delta_ci([d + shift for d in deltas], n_boot=n_boot, seed=7)
    for a, b in zip(base, moved):
        assert b == pytest.approx(a + shift, abs=1e-9 * (1 + abs(a) + abs(shift)))


# --------------------------------------------------------------------------- Splits

HISTORY = st.lists(st.tuples(st.integers(0, 14), VERDICTS, st.integers(0, 40)), max_size=40)
PINS = st.dictionaries(st.integers(0, 14).map(lambda i: f"t{i}"),
                       st.sampled_from(("tune", "held_out", "bogus")), max_size=10)


def _ids(labels):
    return {lb.trace_id for lb in labels}


@FAST
@given(HISTORY, PINS, st.sets(st.integers(0, 14).map(lambda i: f"t{i}"), max_size=4),
       st.floats(0, 1), st.integers())
def test_pinned_split_respects_pins_examples_and_exact_held_out_size(history, pins, examples, ratio, seed):
    """Ledger 1171578/bbbaa4c/e21fe21 (sealed Held-Out, examples leaking into
    Held-Out). Tests: splits partition the latest scored labels by trace; pinned
    traces keep their side; judge examples are always Tune; the Held-Out trace
    count is exactly |pinned held| + clamp(target - |pinned held|, 0, |free|)."""
    labels = [_label(i, t, v, seconds=s) for i, (t, v, s) in enumerate(history)]
    tune, held = split_tune_held_out(labels, ratio, seed, pinned=pins, tune_only_ids=examples)
    scored = [lb for lb in _latest_labels(labels) if lb.verdict != "skip"]
    assert sorted(lb.label_id for lb in tune + held) == sorted(lb.label_id for lb in scored)
    assert not _ids(tune) & _ids(held)
    eff = dict(pins) | {t: "tune" for t in examples}
    if not eff:
        return
    assert all(eff.get(t) != "tune" for t in _ids(held))
    assert all(eff.get(t) != "held_out" for t in _ids(tune))
    traces = _ids(scored)
    pinned_held = {t for t in traces if eff.get(t) == "held_out"}
    free = {t for t in traces if eff.get(t) not in ("tune", "held_out")}
    need = max(0, min(len(free), int(len(traces) * ratio + 0.5) - len(pinned_held)))
    assert len(_ids(held)) == len(pinned_held) + need
    assert split_tune_held_out(labels, ratio, seed, pinned=pins, tune_only_ids=examples) == (tune, held)


@FAST
@given(st.lists(st.tuples(st.integers(0, 5), VERDICTS, st.integers(0, 5)), max_size=20),
       st.randoms(use_true_random=False))
def test_latest_label_prefers_scored_then_newest(history, rnd):
    """Tests: per (trace, check) the kept label is the newest scored one, or the
    newest skip if none is scored; with distinct timestamps the result does not
    depend on file order (the >= tie-break only matters for equal timestamps)."""
    labels = [_label(i, t, v, seconds=10 * s + i) for i, (t, v, s) in enumerate(history)]
    kept = {lb.trace_id: lb for lb in _latest_labels(labels)}
    for trace in _ids(labels):
        mine = [lb for lb in labels if lb.trace_id == trace]
        scored = [lb for lb in mine if lb.verdict != "skip"] or mine
        assert kept[trace] == max(scored, key=lambda lb: lb.created_at)
    shuffled = labels[:]
    rnd.shuffle(shuffled)
    assert sorted(lb.label_id for lb in _latest_labels(shuffled)) == sorted(lb.label_id for lb in kept.values())


@IO
@given(
    st.lists(
        st.tuples(
            st.lists(st.tuples(st.integers(0, 9), st.sampled_from(("pass", "fail"))), max_size=8),
            st.sets(st.integers(0, 9).map(lambda i: f"t{i}"), max_size=2),
            st.floats(0, 1),
        ),
        min_size=1, max_size=5,
    )
)
def test_multi_round_calibration_never_moves_tune_evidence_into_held_out(rounds):
    """Ledger 1171578/e21fe21. Stateful test of the split protocol used by the server:
    each round adds labels, splits with the recorded pins and judge examples, then
    records split use. Invariants: once a trace has trained (Tune) it never enters
    Held-Out; a Held-Out trace stays Held-Out unless it becomes a judge example;
    the evaluation counter counts exactly the rounds that evaluated Held-Out."""
    labels: list[HumanLabel] = []
    ever_tune: set[str] = set()
    ever_example: set[str] = set()
    sealed: set[str] = set()
    evaluations = 0
    with TemporaryDirectory() as root:
        path = Path(root) / "split.json"
        for r, (new, examples, ratio) in enumerate(rounds):
            labels += [_label(len(labels), t, v) for t, v in new]
            ever_example |= examples
            pins = check_pins(load_split_state(path), "c")
            tune, held = split_tune_held_out(labels, ratio, r, pinned=pins, tune_only_ids=examples)
            held_ids = _ids(held)
            assert not held_ids & ever_tune, "Tune evidence leaked into Held-Out"
            assert not held_ids & examples
            assert (sealed - ever_example) <= held_ids
            evaluations += bool(held)
            assert record_split_use(path, "c", tune, held, tune_only_ids=examples) == evaluations
            ever_tune |= _ids(tune) | examples
            sealed |= held_ids


# --------------------------------------------------------------------------- Apply guard


@IO
@given(st.integers(0, 6), st.integers(0, 6), st.integers(0, 3), st.integers(-1, 13))
@example(3, 3, 1, 6)  # abstention fail-open: counts add up but the judge abstained
@example(2, 2, 0, 6)  # held_out_n inflated past what was measured
def test_apply_refuses_abstained_or_incomplete_held_out_and_leaves_file_untouched(
    n_fail, n_pass, n_abstained, held_out_n
):
    """Ledger 97da233/cbb15a2. Tests: apply persists iff the judge decided every
    Held-Out trace (no abstentions and n_fail + n_pass == held_out_n > 0); a refusal
    leaves checks.yaml byte-identical."""
    check = CheckSpec(id="j", name="J", type="llm_judge", rubric="old")
    preview = CalibrationPreview(
        check_id="j", old_rubric="old", new_rubric="new", rationale="", tune_n=1,
        held_out_n=held_out_n,
        before_held_out={},
        after_held_out={"n_human_fail": n_fail, "n_human_pass": n_pass,
                        "n_abstained": n_abstained, "tpr": 1.0, "tnr": 1.0},
        tune_disagreements_used=0, improved_on_held_out=True, unified_diff="",
        old_rubric_version=check.calibration.rubric_version,
        examples_hash=check_examples_hash(check),
        judge_fingerprint=check.judge_fingerprint(),
        held_out_trace_ids=[],
    )
    ok = n_abstained == 0 and held_out_n > 0 and n_fail + n_pass == held_out_n
    with TemporaryDirectory() as root:
        path = Path(root) / "checks.yaml"
        save_checks(ChecksFile(checks=[check]), path)
        before = path.read_bytes()
        if ok:
            applied = apply_calibration(path, "j", preview)
            stored = load_checks(path).checks[0]
            assert stored.rubric == "new" and applied.calibration.held_out_n == held_out_n
            assert stored.calibration_is_current()
        else:
            with pytest.raises(ValueError):
                apply_calibration(path, "j", preview)
            assert path.read_bytes() == before


def test_split_does_not_consume_global_rng():
    """Keeps the deterministic-split contract honest: splits do not consume the
    global RNG (they use a seeded random.Random)."""
    state = random.getstate()
    split_tune_held_out([_label(i, i, "fail" if i % 2 else "pass") for i in range(10)], 0.5, 3)
    assert random.getstate() == state
