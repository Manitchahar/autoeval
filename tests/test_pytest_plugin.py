"""Tests for the native AutoEval pytest plugin."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from autoeval.comparison import Measurement, Observation
from autoeval.generator.checks import save_checks
from autoeval.generator.dataset import save_regression_set
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    Message,
    RegressionCase,
    RegressionSet,
    TraceLineage,
)
from autoeval.pytest_plugin import assert_no_regressions
from autoeval.store import AutoEvalStore

pytest_plugins = ["pytester"]


def test_pyproject_declares_pytest11_entry_point() -> None:
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    assert data["project"]["entry-points"]["pytest11"]["autoeval"] == "autoeval.pytest_plugin"


def test_assert_no_regressions_passes_and_formats_crisp_failure() -> None:
    baseline = Measurement(
        suite="s",
        trials=2,
        observations=[
            Observation(
                case_id="case-1",
                trace_id="tr-1",
                check_id="refund_check",
                passed=True,
                reason="ok",
                step_index=2,
                trial_passes=[True, True],
            ),
            Observation(
                case_id="case-2",
                trace_id="tr-2",
                check_id="tone_check",
                passed=True,
                reason="ok",
                step_index=4,
                trial_passes=[True, True],
            ),
        ],
    )
    improved = Measurement(
        suite="s",
        trials=2,
        observations=[
            Observation(
                case_id="case-1",
                trace_id="tr-1",
                check_id="refund_check",
                passed=True,
                reason="ok",
                step_index=2,
                trial_passes=[True, True],
            ),
            Observation(
                case_id="case-2",
                trace_id="tr-2",
                check_id="tone_check",
                passed=True,
                reason="ok",
                step_index=4,
                trial_passes=[True, True],
            ),
        ],
    )
    assert_no_regressions(baseline, improved)

    regressed = Measurement(
        suite="s",
        trials=2,
        observations=[
            Observation(
                case_id="case-1",
                trace_id="tr-1",
                check_id="refund_check",
                passed=False,
                reason="Issued refund too early",
                step_index=2,
                trial_passes=[False, False],
            ),
            Observation(
                case_id="case-2",
                trace_id="tr-2",
                check_id="tone_check",
                passed=None,
                flaky=True,
                reason="Inconsistent politeness",
                step_index=4,
                trial_passes=[True, False],
            ),
        ],
    )
    with pytest.raises(AssertionError) as exc_info:
        assert_no_regressions(baseline, regressed)
    msg = str(exc_info.value)
    assert "pass^k" in msg
    assert "McNemar p-value" in msg
    assert "case-1" in msg and "refund_check" in msg and "step_index=2" in msg
    assert "Issued refund too early" in msg
    assert "case-2" in msg and "tone_check" in msg and "step_index=4" in msg
    assert "Inconsistent politeness" in msg


def test_pytest_plugin_options_fixture_and_inertness(pytester: pytest.Pytester, tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    store = AutoEvalStore(root=workspace)
    store.upsert_traces([
        CanonicalTrace(
            trace_id="t1",
            lineage=TraceLineage(source_platform="demo", external_trace_id="t1"),
            messages=[
                Message(role="user", step_index=0, content="Say hello"),
                Message(role="assistant", step_index=1, content="hello"),
            ],
        ),
        CanonicalTrace(
            trace_id="t2",
            lineage=TraceLineage(source_platform="demo", external_trace_id="t2"),
            messages=[
                Message(role="user", step_index=0, content="Say hello again"),
                Message(role="assistant", step_index=1, content="silence"),
            ],
        ),
    ])
    save_checks(
        ChecksFile(
            checks=[
                CheckSpec(
                    id="greet",
                    name="Greet",
                    type="regex",
                    params={"pattern": "hello"},
                    examples=[
                        {"label": "pass", "excerpt": "hello"},
                        {"label": "fail", "excerpt": "silence"},
                    ],
                )
            ]
        ),
        workspace / "checks.yaml",
    )
    save_regression_set(
        RegressionSet(cases=[
            RegressionCase(case_id="c1", trace_id="t1", bucket="happy"),
            RegressionCase(case_id="c2", trace_id="t2", bucket="failure"),
        ]),
        workspace / "regression_set.json",
    )

    # 1) Normal test without using autoeval_suite leaves zero .autoeval footprint in pytester dir
    pytester.makepyfile(
        test_plain="""
        def test_unrelated():
            assert 1 + 1 == 2
        """
    )
    plain_res = pytester.runpytest(
        "-p",
        "no:autoeval",
        "-p",
        "autoeval.pytest_plugin",
        "-p",
        "no:asyncio",
        "-W",
        "ignore::pytest.PytestAssertRewriteWarning",
    )
    plain_res.assert_outcomes(passed=1)
    assert not (pytester.path / ".autoeval").exists()

    # 2) Test using autoeval_suite with --autoeval-root and --autoeval-trials
    pytester.makepyfile(
        test_eval="""
        from autoeval.pytest_plugin import assert_no_regressions

        def test_agent_regression(autoeval_suite):
            assert autoeval_suite.default_trials == 3
            baseline = autoeval_suite.run()
            candidate = autoeval_suite.evaluate(lambda req: "hello")
            assert candidate.trials == 3
            assert_no_regressions(baseline, candidate)
        """
    )
    eval_res = pytester.runpytest(
        "-p",
        "no:autoeval",
        "-p",
        "autoeval.pytest_plugin",
        "-p",
        "no:asyncio",
        "-W",
        "ignore::pytest.PytestAssertRewriteWarning",
        "--autoeval-root",
        str(workspace),
        "--autoeval-trials",
        "3",
    )
    eval_res.assert_outcomes(passed=2)

    # 3) Regression test fails crisply through assert_no_regressions
    pytester.makepyfile(
        test_fail="""
        from autoeval.pytest_plugin import assert_no_regressions

        def test_agent_breaks(autoeval_suite):
            baseline = autoeval_suite.run()
            candidate = autoeval_suite.evaluate(lambda req: "goodbye")
            assert_no_regressions(baseline, candidate)
        """
    )
    fail_res = pytester.runpytest(
        "-p",
        "no:autoeval",
        "-p",
        "autoeval.pytest_plugin",
        "-p",
        "no:asyncio",
        "-W",
        "ignore::pytest.PytestAssertRewriteWarning",
        "--autoeval-root",
        str(workspace),
        "--autoeval-trials",
        "2",
        "test_fail.py",
    )
    fail_res.assert_outcomes(failed=1)
    out = fail_res.stdout.str()
    assert "pass^k" in out
    assert "McNemar p-value" in out
    assert "case_id=c1" in out
    assert "check_id=greet" in out


def test_autoeval_suite_defaults_without_cli_options(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        test_default="""
        def test_default_root_uses_tmp(autoeval_suite):
            assert autoeval_suite.default_trials == 1
            assert autoeval_suite.root.exists()
        """
    )
    res = pytester.runpytest(
        "-p",
        "no:autoeval",
        "-p",
        "autoeval.pytest_plugin",
        "-p",
        "no:asyncio",
        "-W",
        "ignore::pytest.PytestAssertRewriteWarning",
    )
    res.assert_outcomes(passed=1)
    assert not (pytester.path / ".autoeval").exists()
