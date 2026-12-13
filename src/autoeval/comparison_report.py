"""Portable diff report. No raw prompts, model outputs, network requests or JavaScript."""

from __future__ import annotations

from html import escape
from pathlib import Path

from autoeval.comparison import Comparison, Measurement

_STYLE = """
:root{color-scheme:light dark;--ink:#192224;--paper:#fbfcfa;--muted:#586567;--line:#dce3df;
--good:#08714c;--bad:#ba3323;--accent:#2362c0;--quiet:#c8d5d2;--tint:#eff3f1}
@media(prefers-color-scheme:dark){:root{--ink:#e5eeeb;--paper:#141919;--muted:#a3b6b2;
--line:#354140;--good:#6cdaa4;--bad:#ff9079;--accent:#99c4ff;--quiet:#435653;--tint:#202928}}
*{box-sizing:border-box}body{margin:0 auto;padding:32px clamp(16px,5vw,62px) 72px;max-width:1050px;
font:15px/1.55 system-ui,sans-serif;color:var(--ink);background:var(--paper);overflow-wrap:anywhere}
header,footer,.line{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header,footer{color:var(--muted);font-size:13px}header{border-bottom:1px solid var(--line);padding-bottom:18px}
strong{font-weight:700;color:var(--ink)}header strong{font-size:18px;letter-spacing:-.5px}
header strong:before{content:"";display:inline-block;width:14px;height:14px;margin-right:9px;
background:linear-gradient(135deg,var(--accent) 42%,transparent 42% 57%,var(--good) 57%)}
h1{font-size:clamp(29px,4vw,44px);line-height:1.1;letter-spacing:-.04em;margin:38px 0 10px}
h2{font-size:18px;margin:30px 0 12px}p{color:var(--muted);margin:6px 0 18px}
.bar{height:11px;background:var(--quiet);border-radius:4px;overflow:hidden;margin:6px 0 16px}
.bar span{height:100%;display:block;background:var(--accent)}
.metrics{display:flex;gap:14px 30px;flex-wrap:wrap;border-block:1px solid var(--line);margin:25px 0;padding:16px 0}
.metrics b{font-size:26px;display:block;font-variant-numeric:tabular-nums}
small,footer{color:var(--muted)}.broke,.regression{color:var(--bad)}.fixed,.passed{color:var(--good)}
code{font:13px/1.5 ui-monospace,Consolas,monospace}details{border-top:1px solid var(--line)}
summary{cursor:pointer;padding:14px 0;display:grid;grid-template-columns:105px 1fr minmax(90px,30%);gap:12px;align-items:center}
summary:hover{background:var(--tint)}summary b{font-size:13px}summary small{text-align:right}
details p{padding:12px;background:var(--tint);font-size:14px}footer{padding-top:18px;border-top:1px solid var(--line)}
@media(max-width:520px){summary{grid-template-columns:91px 1fr}summary small{text-align:left;grid-column:2}}
"""


def render_comparison(
    path: Path,
    baseline: str,
    candidate: str,
    before: Measurement,
    after: Measurement,
    report: Comparison,
) -> None:
    summary = report.summary()
    headings = {
        "regression": "New regressions detected",
        "inconclusive": "More evidence needed",
        "passed": "All checks passed",
        "remaining_failures": "Existing failures remain",
    }
    labels = {
        "broke": "New failures",
        "fixed": "Fixed",
        "still_failing": "Still failing",
        "flaky": "Flaky",
        "inconclusive": "Inconclusive",
    }
    status = summary["status"]
    bars = []
    for name, run in ((baseline, before), (candidate, after)):
        n = sum(r.passed is True for r in run.observations)
        bars.append(
            f'<div class="line"><code>{escape(name)}</code><strong>{n} / {report.comparisons} passed</strong></div>'
            f'<div class="bar"><span style="width:{100 * n / report.comparisons:.2f}%"></span></div>'
        )
    metrics = "".join(
        f'<div class="{key}"><b>{summary[key]}</b><small>{label}</small></div>'
        for key, label in labels.items()
    )
    original = {row.key: row for row in before.observations}
    rows = []
    for change in report.changes:
        prev = original[change.key]
        step = f" · step {change.step_index}" if change.step_index is not None else ""
        rows.append(
            f'<details{" open" if not rows else ""}><summary><b class="{change.status}">'
            f"{labels[change.status]}</b><code>{escape(change.check_id)}</code>"
            f"<small>{escape(change.case_id)}{step} ▾</small></summary>"
            f"<p><code>{escape(change.trace_id)}</code><br><strong>{escape(baseline)}</strong> · {escape(prev.reason)}<br>"
            f"<strong>{escape(candidate)}</strong> · {escape(change.reason)}</p></details>"
        )
    warnings = ""
    if report.unverified_checks:
        warnings = "<p>Unverified checks · " + escape(", ".join(report.unverified_checks)) + "</p>"
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AutoEval · {escape(baseline)} vs {escape(candidate)}</title><style>{_STYLE}</style>
<header><strong>AutoEval</strong><span>Regression report</span></header>
<h1 class="{status}">{headings[status]}</h1>
<p>{report.cases} cases · {report.comparisons} paired check results · {after.trials} candidate trial(s)</p>
{"".join(bars)}<div class="metrics">{metrics}</div>{warnings}
<h2>Check details</h2>{"".join(rows) or "<p>No changes or outstanding failures.</p>"}
<footer><span>Suite fingerprint</span><code>{escape(before.suite[:16])}</code></footer></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
