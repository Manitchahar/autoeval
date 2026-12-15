"""Tests for Tier 1 statistical rigor, pass^k/pass@k comparison, and runner/sdk/cli fixes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from autoeval import AutoEval, suite_lock
from autoeval.calibration.stats import (
    _proportion_variance,
    cluster_bootstrap_delta_ci,
    estimate_pass_rate_ppi,
    exact_mcnemar_p_value,
    required_labels_for_wilson,
    wilson_interval,
    wilson_lower_bound,
)
from autoeval.cli import app
from autoeval.comparison import Comparison, Measurement, Observation
from autoeval.comparison_report import render_comparison
from autoeval.evaluators.runner import (
    _compute_prod_pass_rate,
    compute_per_check_calibrated_rates,
    run_evals,
)
from autoeval.generator.checks import save_checks
from autoeval.generator.dataset import save_regression_set
from autoeval.llm import DemoLLMClient
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    CheckVerdict,
    JudgeCalibrationMeta,
    Message,
    RegressionCase,
    RegressionSet,
    ToolCall,
    ToolDefinition,
    ToolEvent,
    TraceLineage,
)
from autoeval.store import AutoEvalStore


def _trace(trace_id: str, text: str, *, minutes_late: int = 60, tool_error: bool = False) -> CanonicalTrace:
    return CanonicalTrace(
        trace_id=trace_id,
        lineage=TraceLineage(source_platform="demo", external_trace_id=trace_id),
        tool_definitions=[ToolDefinition(name="get_order"), ToolDefinition(name="issue_refund")],
        messages=[
            Message(role="user", step_index=0, content=f"Order for {trace_id}"),
            Message(
                role="assistant",
                step_index=1,
                content="",
                tool_calls=[ToolCall(id=f"c-{trace_id}", name="get_order", arguments={"order_id": trace_id})],
            ),
            Message(
                role="tool",
                step_index=2,
                tool_call_id=f"c-{trace_id}",
                content=json.dumps({"minutes_late": minutes_late}),
            ),
            Message(role="assistant", step_index=3, content=text),
        ],
        tool_events=[
            ToolEvent(
                step_index=1,
                tool_call_id=f"c-{trace_id}",
                name="get_order",
                arguments={"order_id": trace_id},
                result={"minutes_late": minutes_late},
                is_error=tool_error,
                error_message="503" if tool_error else None,
            )
        ],
    )


# ---- 1. Statistical Rigor in stats.py --------------------------------------


def test_proportion_variance_uses_jeffreys_n_plus_one_denominator() -> None:
    assert _proportion_variance(0.5, 0) == 0.25
    smoothed = (1.0 * 9 + 0.5) / 10.0
    assert _proportion_variance(1.0, 9) == pytest.approx(smoothed * (1.0 - smoothed) / 10.0)


def test_wilson_lower_bound_and_required_labels() -> None:
    assert wilson_lower_bound(17, 20) == wilson_interval(17, 20)[0]
    assert wilson_lower_bound(0, 0) == 0.0

    n = required_labels_for_wilson(0.85, target_lower=0.70)
    assert n == 36
    # Continuous Wilson bound at p=0.85 must cross 0.70 at n and be below at n-1.
    assert wilson_lower_bound(round(0.85 * n), n) >= 0.70

    n_perfect = required_labels_for_wilson(1.0, target_lower=0.90)
    assert wilson_lower_bound(n_perfect, n_perfect) >= 0.90
    assert wilson_lower_bound(n_perfect - 1, n_perfect - 1) < 0.90

    with pytest.raises(ValueError):
        required_labels_for_wilson(0.65, target_lower=0.70)
    with pytest.raises(ValueError):
        required_labels_for_wilson(0.90, target_lower=1.0)


def test_estimate_pass_rate_ppi_reduces_variance_when_correlated() -> None:
    # Judge strongly tracks human labels on n=40 labeled, plus N=400 unlabeled.
    human_y = [1 if i % 4 != 0 else 0 for i in range(40)]
    judge_labeled = [1 if i % 4 != 0 else 0 for i in range(40)]
    judge_unlabeled = [1 if i % 4 != 0 else 0 for i in range(400)]

    res = estimate_pass_rate_ppi(human_y, judge_labeled, judge_unlabeled)
    classical = estimate_pass_rate_ppi(human_y, [1] * 40, [1] * 400)

    assert res["method"] == "ppi++"
    assert res["n_labeled"] == 40
    assert res["n_unlabeled"] == 400
    assert res["lambda_hat"] == pytest.approx(1.0 / (1.0 + 40 / 400))
    assert res["estimate"] == pytest.approx(0.75)
    assert res["se"] < classical["se"]
    assert 0.0 <= res["ci_low"] <= res["estimate"] <= res["ci_high"] <= 1.0


def test_estimate_pass_rate_ppi_collapses_when_uncorrelated_or_constant() -> None:
    human_y = [1, 0, 1, 0, 1, 0, 1, 0]
    # Constant judge -> var(f) == 0 -> lambda_hat == 0
    const_res = estimate_pass_rate_ppi(human_y, [1] * 8, [1] * 100)
    assert const_res["lambda_hat"] == 0.0
    assert const_res["estimate"] == pytest.approx(0.5)

    # Uncorrelated judge -> cov(Y, f) == 0 -> lambda_hat == 0
    uncorr_f = [1, 1, 0, 0, 1, 1, 0, 0]
    uncorr_res = estimate_pass_rate_ppi(human_y, uncorr_f, [1, 0] * 50)
    assert uncorr_res["lambda_hat"] == pytest.approx(0.0)
    assert uncorr_res["estimate"] == pytest.approx(0.5)
    assert uncorr_res["se"] == pytest.approx(const_res["se"])

    # Empty unlabeled set -> collapses cleanly to classical human estimate
    no_unlab = estimate_pass_rate_ppi(human_y, human_y, [])
    assert no_unlab["lambda_hat"] == 0.0
    assert no_unlab["n_unlabeled"] == 0
    assert no_unlab["estimate"] == pytest.approx(0.5)


def test_estimate_pass_rate_active_ppi_propensities_and_clipping() -> None:
    # Oversample failures (pi=0.5, weight=2) vs passes (pi=0.02 -> clipped to 0.1, weight=10).
    human_y = [0, 0, 1, 1]
    judge_lab = [0, 0, 1, 1]
    propensities = [0.5, 0.5, 0.02, 0.02]
    # Clipped weights: 2, 2, 10, 10 -> total 24 -> true reweighted pass share = 20/24 = 5/6
    res = estimate_pass_rate_ppi(human_y, judge_lab, [1, 1, 1, 0] * 25, propensities=propensities)
    assert res["method"] == "active_ppi"
    assert res["lambda_hat"] > 0
    assert 0.0 <= res["ci_low"] <= res["estimate"] <= res["ci_high"] <= 1.0

    # When unlabeled agrees with weighted labeled, estimate stays near 5/6.
    res_const = estimate_pass_rate_ppi(human_y, [1] * 4, [1] * 20, propensities=propensities)
    assert res_const["estimate"] == pytest.approx(20 / 24)

    with pytest.raises(ValueError):
        estimate_pass_rate_ppi(human_y, judge_lab, [1, 0], propensities=[0.5, 0.0, 0.5, 0.5])
    with pytest.raises(ValueError):
        estimate_pass_rate_ppi(human_y, judge_lab, [1, 0], propensities=[0.5, -0.1, 0.5, 0.5])


def test_exact_mcnemar_and_cluster_bootstrap() -> None:
    assert exact_mcnemar_p_value(0, 0) == 1.0
    assert exact_mcnemar_p_value(4, 4) == 1.0
    assert exact_mcnemar_p_value(10, 0) == pytest.approx(2.0 * (0.5**10))
    assert exact_mcnemar_p_value(0, 10) == pytest.approx(exact_mcnemar_p_value(10, 0))
    assert 0.0 < exact_mcnemar_p_value(600, 500) <= 1.0  # >1000 pairs must not overflow

    mean_d, lo, hi = cluster_bootstrap_delta_ci([1.0, 1.0, 0.0, 1.0, -1.0, 1.0], n_boot=500, seed=7)
    assert mean_d == pytest.approx(0.5)
    assert lo <= mean_d <= hi
    assert cluster_bootstrap_delta_ci([0.25]) == (0.25, 0.25, 0.25)
    assert cluster_bootstrap_delta_ci([]) == (0.0, 0.0, 0.0)


# ---- 2. pass^k, pass@k, Paired Stats & HTML Report -------------------------


def test_measurement_pass_at_k_pow_k_flaky_and_legacy_json() -> None:
    m = Measurement(
        suite="s1",
        trials=3,
        observations=[
            # Case 1: passes all trials on both checks -> pass@k=1, pass^k=1
            Observation(
                case_id="c1", trace_id="t1", check_id="a", passed=True,
                reason="ok", trial_passes=[True, True, True],
            ),
            Observation(
                case_id="c1", trace_id="t1", check_id="b", passed=True,
                reason="ok", trial_passes=[True, True, True],
            ),
            # Case 2: flaky on check a -> pass@k=1, pass^k=0, flaky=True
            Observation(
                case_id="c2", trace_id="t2", check_id="a", passed=None, flaky=True,
                reason="flaked", trial_passes=[True, False, True],
            ),
            Observation(
                case_id="c2", trace_id="t2", check_id="b", passed=True,
                reason="ok", trial_passes=[True, True, True],
            ),
            # Case 3: all failed on check a -> pass@k=0, pass^k=0
            Observation(
                case_id="c3", trace_id="t3", check_id="a", passed=False,
                reason="bad", trial_passes=[False, False, False],
            ),
            Observation(
                case_id="c3", trace_id="t3", check_id="b", passed=True,
                reason="ok", trial_passes=[True, True, True],
            ),
        ],
    )
    assert m.pass_at_k == pytest.approx(2 / 3)
    assert m.pass_pow_k == pytest.approx(1 / 3)
    assert m.flaky_rate == pytest.approx(1 / 3)

    # Backward compatible loading from older JSON without trial_passes
    legacy_payload = json.dumps({
        "suite": "s1",
        "trials": 1,
        "observations": [
            {"case_id": "c1", "trace_id": "t1", "check_id": "a", "passed": True, "reason": "ok"},
            {"case_id": "c2", "trace_id": "t2", "check_id": "a", "passed": False, "reason": "no"},
        ],
    })
    loaded = Measurement.model_validate_json(legacy_payload)
    assert loaded.observations[0].trial_passes == []
    assert loaded.pass_at_k == pytest.approx(0.5)
    assert loaded.pass_pow_k == pytest.approx(0.5)
    assert loaded.flaky_rate == 0.0


def test_comparison_stats_compact_and_html_report(tmp_path: Path) -> None:
    before = Measurement(
        suite="abc",
        trials=1,
        observations=[
            Observation(case_id=f"c{i}", trace_id=f"t{i}", check_id="chk", passed=False, reason="fail", trial_passes=[False])
            for i in range(6)
        ] + [
            Observation(case_id="c6", trace_id="t6", check_id="chk", passed=True, reason="ok", trial_passes=[True]),
        ],
    )
    after = Measurement(
        suite="abc",
        trials=2,
        observations=[
            Observation(case_id=f"c{i}", trace_id=f"t{i}", check_id="chk", passed=True, reason="ok", trial_passes=[True, True])
            for i in range(6)
        ] + [
            Observation(case_id="c6", trace_id="t6", check_id="chk", passed=None, flaky=True, reason="flaked", trial_passes=[True, False]),
        ],
    )
    comp = before.compare(after)
    expected_keys = {
        "mcnemar_p_value",
        "case_delta",
        "cluster_ci_low",
        "cluster_ci_high",
        "baseline_pass_pow_k",
        "candidate_pass_pow_k",
        "baseline_pass_at_k",
        "candidate_pass_at_k",
        "baseline_flaky_rate",
        "candidate_flaky_rate",
    }
    assert expected_keys <= comp.stats.keys()
    # 6 cases fixed, 1 case broke (pass -> flaky so pass^k went 1 -> 0)
    assert comp.stats["mcnemar_p_value"] == pytest.approx(exact_mcnemar_p_value(6, 1))
    assert comp.stats["baseline_pass_pow_k"] == pytest.approx(1 / 7)
    assert comp.stats["candidate_pass_pow_k"] == pytest.approx(6 / 7)
    assert comp.stats["candidate_pass_at_k"] == pytest.approx(1.0)
    assert comp.stats["candidate_flaky_rate"] == pytest.approx(1 / 7)
    assert comp.stats["case_delta"] == pytest.approx(5 / 7)

    compact = comp.compact()
    assert compact["stats"] == comp.stats
    assert compact["fixed"] == 6 and compact["flaky"] == 1

    # Backward compatibility: Comparison without stats
    plain = Comparison(cases=1, comparisons=1, changes=[])
    assert plain.stats == {}

    out = tmp_path / "report.html"
    render_comparison(out, "base", "cand", before, after, comp)
    html = out.read_text(encoding="utf-8")
    assert "pass^k" in html
    assert "pass@k" in html
    assert "McNemar p-value" in html
    assert "95% Clustered CI" in html
    assert "<script" not in html


# ---- 3. Core Bug Fixes: runner, sdk, cli -----------------------------------


def test_runner_honors_applicable_check_ids_and_surfaces_per_check_calibration(tmp_path: Path) -> None:
    store = AutoEvalStore(root=tmp_path)
    # t1 says "yes", t2 says "no". Check A requires "yes", Check B requires "no".
    t1 = _trace("t1", "yes")
    t2 = _trace("t2", "no")
    store.upsert_traces([t1, t2])

    checks = ChecksFile(checks=[
        CheckSpec(id="chk_yes", name="Yes", type="regex", params={"pattern": "yes"}),
        CheckSpec(id="chk_no", name="No", type="regex", params={"pattern": "no"}),
    ])
    reg = RegressionSet(cases=[
        RegressionCase(case_id="c1", trace_id="t1", bucket="happy", applicable_check_ids=["chk_yes"]),
        RegressionCase(case_id="c2", trace_id="t2", bucket="happy", applicable_check_ids=["chk_no"]),
        RegressionCase(case_id="c3", trace_id="t1", bucket="edge", applicable_check_ids=[]),  # empty -> all checks
    ])
    # Wait: validate_suite requires unique trace_ids across cases, so test 2 cases with different traces.
    reg = RegressionSet(cases=[
        RegressionCase(case_id="c1", trace_id="t1", bucket="happy", applicable_check_ids=["chk_yes"]),
        RegressionCase(case_id="c2", trace_id="t2", bucket="happy", applicable_check_ids=["chk_no"]),
    ])
    summary = run_evals(store, checks, reg, DemoLLMClient(), prod_sample_size=2)
    # Prod sample checks ALL checks on t1 and t2 -> neither passes both chk_yes and chk_no -> 0%
    assert summary.prod_pass_rate is not None
    assert summary.prod_pass_rate.raw_pass_rate == 0.0
    # Regression set evaluates only applicable_check_ids -> both c1 and c2 pass -> 100%!
    assert summary.regression_n == 2
    assert summary.regression_passed == 2
    assert summary.regression_pass_rate == 1.0

    # Empty applicable_check_ids evaluates all checks
    reg_all = RegressionSet(cases=[
        RegressionCase(case_id="c1", trace_id="t1", bucket="happy", applicable_check_ids=[]),
    ])
    summary_all = run_evals(store, checks, reg_all, DemoLLMClient(), prod_sample_size=0)
    assert summary_all.regression_passed == 0

    # Multi-check composite with calibrated judge surfaces per-check Rogan-Gladen rates
    judge_check = CheckSpec(
        id="chk_judge",
        name="Judge",
        type="llm_judge",
        rubric="Follow policy.",
        calibration=JudgeCalibrationMeta(
            held_out_tpr=0.85,
            held_out_tnr=0.90,
            held_out_n=20,
            held_out_n_fail=10,
            held_out_n_pass=10,
        ),
    )
    judge_check.calibration.judge_fingerprint = judge_check.judge_fingerprint()
    verdicts = [
        CheckVerdict(trace_id=f"tr-{i}", check_id="chk_yes", passed=True) for i in range(10)
    ] + [
        CheckVerdict(trace_id=f"tr-{i}", check_id="chk_judge", passed=(i < 8)) for i in range(10)
    ]
    per_check = compute_per_check_calibrated_rates(verdicts, [checks.checks[0], judge_check])
    assert per_check["chk_yes"].is_bias_corrected is False
    assert per_check["chk_judge"].is_bias_corrected is True

    composite_est = _compute_prod_pass_rate(
        8, 10, [checks.checks[0], judge_check], all_verdicts=verdicts
    )
    assert composite_est.is_bias_corrected is False
    assert composite_est.warning is not None
    assert "chk_judge=" in composite_est.warning
    assert "Rogan-Gladen" in composite_est.warning


def test_sdk_honors_applicable_check_ids_and_records_trial_passes(tmp_path: Path) -> None:
    store = AutoEvalStore(root=tmp_path)
    t1 = _trace("t1", "alpha")
    t2 = _trace("t2", "beta")
    store.upsert_traces([t1, t2])
    save_checks(
        ChecksFile(checks=[
            CheckSpec(id="has_alpha", name="Alpha", type="regex", params={"pattern": "alpha"}),
            CheckSpec(id="has_beta", name="Beta", type="regex", params={"pattern": "beta"}),
        ]),
        tmp_path / "checks.yaml",
    )
    save_regression_set(
        RegressionSet(cases=[
            RegressionCase(case_id="c1", trace_id="t1", bucket="happy", applicable_check_ids=["has_alpha"]),
            RegressionCase(case_id="c2", trace_id="t2", bucket="happy", applicable_check_ids=["has_beta"]),
        ]),
        tmp_path / "regression_set.json",
    )

    ev = AutoEval(tmp_path)
    base = ev.run()
    assert len(base.observations) == 2
    assert {(o.case_id, o.check_id) for o in base.observations} == {("c1", "has_alpha"), ("c2", "has_beta")}
    assert all(o.passed is True and o.trial_passes == [True] for o in base.observations)

    calls = {"t1": 0, "t2": 0}

    def flaky_candidate(req: dict) -> dict:
        tid = req["trace_id"]
        calls[tid] += 1
        if tid == "t1":
            text = "alpha" if calls[tid] == 1 else "missing"
        else:
            text = "beta"
        return {
            "trace_id": tid,
            "messages": [*req["messages"], {"role": "assistant", "content": text}],
            "metrics": {"total_latency_ms": 10.0, "total_tokens": 10},
        }

    cand = ev.evaluate(flaky_candidate, trials=2)
    c1_obs = next(o for o in cand.observations if o.case_id == "c1")
    c2_obs = next(o for o in cand.observations if o.case_id == "c2")
    assert c1_obs.flaky is True
    assert c1_obs.passed is None
    assert c1_obs.trial_passes == [True, False]
    assert c2_obs.flaky is False
    assert c2_obs.passed is True
    assert c2_obs.trial_passes == [True, True]
    assert cand.pass_at_k == pytest.approx(1.0)
    assert cand.pass_pow_k == pytest.approx(0.5)
    assert cand.flaky_rate == pytest.approx(0.5)


def test_cli_replay_verifies_suite_lock_and_allows_override(tmp_path: Path) -> None:
    store = AutoEvalStore(root=tmp_path)
    tr = _trace("t1", "ok")
    tr.lineage.source_platform = "demo"
    store.upsert_traces([tr])
    save_checks(
        ChecksFile(checks=[CheckSpec(id="ok", name="OK", type="regex", params={"pattern": "ok"})]),
        tmp_path / "checks.yaml",
    )
    save_regression_set(
        RegressionSet(cases=[RegressionCase(case_id="c1", trace_id="t1", bucket="happy")]),
        tmp_path / "regression_set.json",
    )

    runner = CliRunner()
    # Without suite.lock: existing behavior preserved
    unlocked = runner.invoke(app, ["replay", "--root", str(tmp_path), "--demo", "--k", "1", "--json"])
    assert unlocked.exit_code == 0, unlocked.output

    # Freeze suite and verify valid replay passes
    suite_lock.write_lock(tmp_path)
    valid = runner.invoke(app, ["replay", "--root", str(tmp_path), "--demo", "--k", "1", "--json"])
    assert valid.exit_code == 0, valid.output

    # Tamper with checks.yaml -> fails closed unless --allow-unlocked
    (tmp_path / "checks.yaml").write_text(
        (tmp_path / "checks.yaml").read_text(encoding="utf-8") + "\n# tampered\n",
        encoding="utf-8",
    )
    blocked = runner.invoke(app, ["replay", "--root", str(tmp_path), "--demo", "--k", "1", "--json"])
    assert blocked.exit_code == 1
    assert "changed since it was frozen" in blocked.output

    overridden = runner.invoke(
        app, ["replay", "--root", str(tmp_path), "--demo", "--k", "1", "--allow-unlocked", "--json"]
    )
    assert overridden.exit_code == 0, overridden.output
