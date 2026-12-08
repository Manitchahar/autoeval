"""Static, self-contained HTML scan report (`.autoeval/reports/scan_latest.html`).

Zero external assets: inline CSS, inline SVG and a few lines of vanilla JS, so
the file is safe to open offline, attach to a PR, or archive. Only redacted
trace content is rendered.

Visual system: a single-column editorial sheet on warm paper (light) or
charcoal (dark), hairline dividers instead of cards, system type, and one
restrained slate-teal accent. Light/dark follows the OS, `?theme=light|dark`,
or the in-page toggle.
"""

from __future__ import annotations

import html
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from autoeval.models import CanonicalTrace, FailureMode, ScanSummary

_SEV_RANK = {"high": 0, "medium": 1, "low": 2}
# source -> (label, css class, tooltip)
_PROVENANCE = {
    "deterministic": ("code", "code", "Found by $0 deterministic Python detectors"),
    "llm": ("llm", "llm", "Found by LLM failure discovery on redacted traces"),
    "mixed": ("code + llm", "mixed", "Confirmed by both deterministic detectors and LLM discovery"),
}
_PII_RE = re.compile(r"&lt;([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*_\d+)&gt;")
_MAX_EXCERPTS = 3
_MAX_TEXT = 900
_CHART_LABEL_CHARS = 46


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _rich(text: str, limit: int = _MAX_TEXT) -> str:
    text = text or ""
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return _PII_RE.sub(r'<span class="pii">&lt;\1&gt;</span>', _e(text))


def _json_inline(value: Any, limit: int = 220) -> str:
    try:
        s = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        s = str(value)
    return _rich(s, limit)


def _args_inline(value: Any, limit: int = 220) -> str:
    """Render tool arguments as a call signature: ``order_id="ORD-1", amount=29.5``."""
    if isinstance(value, dict):
        parts = []
        for k, v in value.items():
            try:
                parts.append(f"{k}={json.dumps(v, ensure_ascii=False, default=str)}")
            except (TypeError, ValueError):
                parts.append(f"{k}={v}")
        return _rich(", ".join(parts), limit)
    return _json_inline(value, limit)


def _pct(n: float, d: float) -> float:
    return 0.0 if not d else max(0.0, min(100.0, 100.0 * n / d))


def _fmt_dt(dt: datetime) -> str:
    try:
        return dt.strftime("%b %d, %Y · %H:%M UTC").replace(" 0", " ")
    except (ValueError, AttributeError):
        return str(dt)


def _usd(v: float) -> str:
    return f"${v:.4f}" if 0 < v < 0.01 else f"${v:.2f}"


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _rank_modes(modes: list[FailureMode]) -> list[FailureMode]:
    live = [m for m in modes if m.status not in ("dropped", "merged")]
    return sorted(live, key=lambda m: (_SEV_RANK.get(m.severity, 3), -len(set(m.trace_ids)), m.name))


def _prov(mode: FailureMode) -> tuple[str, str, str]:
    return _PROVENANCE.get(mode.source, (str(mode.source), "code", ""))


# ---------------------------------------------------------------------------
# Icons (16px, stroke 1.6)
# ---------------------------------------------------------------------------

_ICON_PATHS = {
    "chev": '<path d="m9 6 6 6-6 6"/>',
    "arrow": '<path d="M5 12h14M13 6l6 6-6 6"/>',
    "contrast": '<circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 1 0 16z" fill="currentColor" stroke="none"/>',
}


def _icon(name: str, cls: str = "") -> str:
    return (
        f'<svg class="i {cls}" viewBox="0 0 24 24" aria-hidden="true">{_ICON_PATHS[name]}</svg>'
    )


_MARK = (
    '<svg class="mark" viewBox="0 0 20 20" aria-hidden="true">'
    '<rect x="1" y="1" width="18" height="18" rx="5" fill="var(--foreground)"/>'
    '<path d="M5.5 10.5l3 3 6-7" stroke="var(--background)" stroke-width="1.9" fill="none" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)


# ---------------------------------------------------------------------------
# Trace excerpts
# ---------------------------------------------------------------------------


def _row(role: str, step: int | None, body: str, *, code: bool = False, err: bool = False) -> str:
    ccls = "ex-c code" if code else "ex-c"
    rcls = f"ex-r r-{_e(role)}"
    if err:
        ccls += " err"
        rcls += " err"
    return (
        f'<div class="ex-row"><span class="ex-step">{_e(step if step is not None else "–")}</span>'
        f'<span class="{rcls}">{_e(role)}</span><div class="{ccls}">{body}</div></div>'
    )


def _excerpt(trace: CanonicalTrace) -> str:
    rows: list[str] = []
    events = list(trace.effective_tool_events(redacted=True))
    by_call = {e.tool_call_id: e for e in events if e.tool_call_id}
    shown: set[int] = set()

    for m in trace.effective_messages(redacted=True):
        if m.role == "system":
            continue
        if m.role == "tool":
            ev = by_call.get(m.tool_call_id or "")
            if ev is not None and id(ev) in shown:
                continue
            if ev is not None:
                shown.add(id(ev))
            err = bool(ev and ev.is_error)
            rows.append(_row("error" if err else "result", m.step_index, _rich(m.content, 400), code=True, err=err))
            continue
        if m.content:
            rows.append(_row(m.role, m.step_index, _rich(m.content)))
        elif m.role == "assistant" and not m.tool_calls:
            rows.append(_row(m.role, m.step_index, '<span class="faint">Empty response</span>'))
        for tc in m.tool_calls:
            rows.append(_row("call", m.step_index, f"<b>{_e(tc.name)}</b>({_args_inline(tc.arguments)})", code=True))
            ev = by_call.get(tc.id)
            if ev is None:
                ev = next(
                    (e for e in events if id(e) not in shown and e.name == tc.name and e.step_index >= m.step_index),
                    None,
                )
            if ev is not None:
                shown.add(id(ev))
                body = ev.error_message or ev.result_text or (
                    json.dumps(ev.result, default=str) if ev.result is not None else ""
                )
                rows.append(
                    _row("error" if ev.is_error else "result", ev.step_index, _rich(body, 400), code=True, err=ev.is_error)
                )
    for ev in events:
        if id(ev) not in shown:
            body = ev.error_message or ev.result_text or ""
            rows.append(_row(ev.name, ev.step_index, _rich(body, 400), code=True, err=ev.is_error))

    m = trace.metrics
    tokens = m.total_tokens or (m.input_tokens + m.output_tokens)
    meta = [
        f'<span class="ex-id">{_e(trace.trace_id)}</span>',
        f"{m.total_latency_ms / 1000:.2f}s" if m.total_latency_ms else "",
        f"{tokens:,} tok" if tokens else "",
        _e(m.model) if m.model else "",
        f'<span class="pii-n">{trace.pii_redacted_count} PII redacted</span>' if trace.pii_redacted_count else "",
        '<span class="cap ok">replay-ready</span>' if trace.capabilities.can_replay_step else '<span class="cap">eval-only</span>',
    ]
    sep = '<span class="sep">·</span>'
    empty = '<div class="faint">Empty trace.</div>'
    return (
        f'<details class="excerpt"><summary>{_icon("chev", "chev")}'
        f'<span class="ex-meta">{sep.join(x for x in meta if x)}</span></summary>'
        f'<div class="ex-body">{"".join(rows) or empty}</div></details>'
    )


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _distribution_svg(modes: list[FailureMode], n_traces: int) -> str:
    """Horizontal bar chart of failure modes ranked by affected trace count."""
    ranked = sorted(modes, key=lambda m: (-len(set(m.trace_ids)), _SEV_RANK.get(m.severity, 3), m.name))
    max_n = max((len(set(m.trace_ids)) for m in ranked), default=0) or 1
    width, label_w, count_w, row_h, bar_h = 896, 340, 84, 32, 10
    bar_x0 = label_w + 12
    bar_w = width - bar_x0 - count_w
    height = row_h * len(ranked) + 4
    rows: list[str] = []
    for i, m in enumerate(ranked):
        n = len(set(m.trace_ids))
        y = i * row_h + 2
        cy = y + row_h / 2
        _, cls, _ = _prov(m)
        name = m.name if len(m.name) <= _CHART_LABEL_CHARS else m.name[: _CHART_LABEL_CHARS - 1].rstrip() + "…"
        w = max(2.0, bar_w * n / max_n)
        rows.append(
            f'<g><title>{_e(m.name)} · {n} of {n_traces} traces</title>'
            f'<text class="c-label" x="0" y="{cy + 4.5:.1f}">{_e(name)}</text>'
            f'<rect class="c-track" x="{bar_x0}" y="{cy - bar_h / 2:.1f}" width="{bar_w}" height="{bar_h}" rx="2"/>'
            f'<rect class="c-bar {cls}" x="{bar_x0}" y="{cy - bar_h / 2:.1f}" width="{w:.1f}" height="{bar_h}" rx="2"/>'
            f'<text class="c-count" x="{width}" y="{cy + 4.5:.1f}" text-anchor="end">'
            f'<tspan class="c-n">{n}</tspan> · {_pct(n, n_traces):.0f}%</text></g>'
        )
        if i:
            rows.insert(-1, f'<line class="c-rule" x1="0" y1="{y}" x2="{width}" y2="{y}"/>')
    return (
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Failure modes ranked by affected traces">{"".join(rows)}</svg>'
    )


def _mode_section(mode: FailureMode, n_traces: int, traces_by_id: dict[str, CanonicalTrace]) -> str:
    affected = sorted(set(mode.trace_ids))
    share = _pct(len(affected), n_traces)
    prov_label, prov_cls, prov_tip = _prov(mode)

    quotes = [q for q in mode.sample_quotes[:3] if q]
    if quotes:
        first_q = f"<p>{_rich(quotes[0], 260)}</p>"
        rest_q = (
            f'<details class="ev-more"><summary>+{len(quotes) - 1} more evidence snippet{"s" if len(quotes) > 2 else ""}</summary>'
            + "".join(f"<p>{_rich(q, 260)}</p>" for q in quotes[1:])
            + "</details>"
            if len(quotes) > 1
            else ""
        )
        evidence = f'<h4>Evidence</h4><div class="evidence">{first_q}{rest_q}</div>'
    else:
        evidence = ""

    questions = ""
    if mode.clarifying_questions:
        items = []
        for q in mode.clarifying_questions[:3]:
            ans = mode.clarifying_answers.get(q)
            items.append(f"<li>{_e(q)}" + (f'<span class="ans">{_e(ans)}</span>' if ans else "") + "</li>")
        questions = f'<h4>Clarifying questions</h4><ul class="qs">{"".join(items)}</ul>'

    picked = [traces_by_id[t] for t in affected if t in traces_by_id][:_MAX_EXCERPTS]
    excerpts = "".join(_excerpt(t) for t in picked)
    more = len(affected) - len(picked)
    excerpt_block = ""
    if excerpts:
        more_line = (
            f'<div class="more">{_plural(more, "more affected trace")} not shown</div>' if more > 0 else ""
        )
        excerpt_block = f'<h4>Redacted trace excerpts</h4><div class="excerpts">{excerpts}</div>{more_line}'

    status = f'<span class="status s-{_e(mode.status)}">{_e(mode.status)}</span>' if mode.status != "pending" else ""
    suggested = (
        f'<span>suggested check <span class="mono">{_e(mode.suggested_check_type)}</span></span>'
        if mode.suggested_check_type
        else ""
    )
    return f"""
<article class="mode" id="{_e(mode.mode_id)}">
  <header class="mode-h">
    <h3>{_e(mode.name)}</h3>
    <div class="badges">
      <span class="prov {prov_cls}" title="{_e(prov_tip)}"><i></i>{_e(prov_label)}</span>
      <span class="sev {_e(mode.severity)}">{_e(mode.severity)}</span>{status}
    </div>
  </header>
  <div class="mode-stats">
    <span class="count"><b>{len(affected)}</b> / {n_traces} · {share:.0f}%</span>
    <span class="minibar" aria-hidden="true"><i class="{prov_cls}" style="width:{share:.1f}%"></i></span>
    <span class="mono">{_e(mode.mode_id)}</span>{suggested}
  </div>
  <p class="desc">{_e(mode.description)}</p>
  {evidence}
  {questions}
  {excerpt_block}
</article>"""


def _traces_near(output_path: Path, summary: ScanSummary) -> list[CanonicalTrace]:
    """Best-effort trace lookup for the 2-arg call form: reports live in
    ``.autoeval/reports/`` next to ``.autoeval/autoeval.db``."""
    db = output_path.resolve().parent.parent / "autoeval.db"
    if not db.exists():
        return []
    from autoeval.store import AutoEvalStore

    store = AutoEvalStore(path=db)
    wanted = {tid for m in summary.failure_modes for tid in m.trace_ids}
    traces = store.list_traces(limit=max(summary.traces_scanned, 1))
    have = {t.trace_id for t in traces}
    for tid in wanted - have:
        t = store.get_trace(tid)
        if t is not None:
            traces.append(t)
    return traces


def render_scan_report(
    summary: ScanSummary,
    traces: list[CanonicalTrace] | Path | str | None = None,
    output_path: Path | str | None = None,
) -> Path:
    """Write a self-contained static HTML scan report and return its path.

    Canonical form: ``render_scan_report(summary, traces, output_path)``.
    ``render_scan_report(summary, output_path)`` is also accepted; traces are
    then loaded from the workspace store beside the reports directory.
    """
    if isinstance(traces, (str, Path)) and output_path is None:
        output_path, traces = traces, None
    if output_path is None:
        raise TypeError("render_scan_report() requires an output_path")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if traces is None:
        traces = _traces_near(output_path, summary)

    traces_by_id = {t.trace_id: t for t in traces}
    n_traces = summary.traces_scanned or len(traces)
    n_loaded = len(traces)
    replay_ready = sum(1 for t in traces if t.capabilities.can_replay_step)
    eval_only = n_loaded - replay_ready
    pii_total = sum(t.pii_redacted_count for t in traces)
    modes = _rank_modes(summary.failure_modes)
    n_high = sum(1 for m in modes if m.severity == "high")
    affected_all = {tid for m in modes for tid in m.trace_ids}
    spend_pct = _pct(summary.llm_cost_usd, summary.budget_usd)
    replay_pct = _pct(replay_ready, n_loaded)
    over_budget = summary.llm_cost_usd > summary.budget_usd

    title = f"{_plural(len(modes), 'failure mode')} across {_plural(n_traces, 'trace')}"
    sep = '<span class="sep">·</span>'
    meta = sep.join(
        [
            f"<span>{_e(_fmt_dt(summary.created_at))}</span>",
            f'<span>harness: <b class="mono">{_e(summary.harness_used)}</b></span>',
            f'<span><b>{_usd(summary.llm_cost_usd)}</b> / {_usd(summary.budget_usd)}</span>',
            f"<span><b>{replay_ready}/{n_loaded}</b> replay-ready</span>",
            f"<span><b>{pii_total:,}</b> PII redacted</span>",
            f'<span class="mono">{_e(summary.scan_id)}</span>',
        ]
    )

    ledger_cells = [
        ("Traces scanned", f"{n_traces:,}", f"{len(affected_all):,} with a failure" if modes else "none flagged"),
        ("Failure modes", f"{len(modes):,}", f"{n_high} high severity" if modes else "—"),
        ("Deterministic findings", f"{summary.deterministic_findings:,}", "$0 Python detectors"),
        ("LLM findings", f"{summary.llm_findings:,}", f"{_usd(summary.llm_cost_usd)} spent"),
        ("PII redacted", f"{pii_total:,}", "before any LLM call"),
    ]
    ledger = "".join(
        f'<div class="cell"><div class="cell-l">{_e(lbl)}</div><div class="cell-v">{_e(v)}</div>'
        f'<div class="cell-s">{_e(s)}</div></div>'
        for lbl, v, s in ledger_cells
    )

    meters = f"""
    <div class="meters">
      <div class="meter">
        <div class="meter-l"><span>Replay capability</span><span><b>{replay_ready}</b> / {n_loaded} replay-ready · {eval_only} eval-only</span></div>
        <div class="track"><i class="ok" style="width:{replay_pct:.1f}%"></i></div>
      </div>
      <div class="meter">
        <div class="meter-l"><span>LLM spend</span><span><b>{_usd(summary.llm_cost_usd)}</b> of {_usd(summary.budget_usd)} budget</span></div>
        <div class="track"><i class="{"over" if over_budget else "spend"}" style="width:{spend_pct:.1f}%"></i></div>
      </div>
    </div>"""

    if modes:
        present = {_prov(m)[1] for m in modes}
        legend_items = [
            ("code", "code · deterministic, reproducible"),
            ("llm", "llm · semantic, from redacted traces"),
            ("mixed", "code + llm"),
        ]
        legend = "".join(
            f'<span><i class="sw {cls}"></i>{_e(txt)}</span>' for cls, txt in legend_items if cls in present
        )
        distribution = f"""
  <section class="sec">
    <div class="sec-h"><h2>Distribution</h2><p>Failure modes ranked by affected traces.</p></div>
    <div class="chart-wrap">{_distribution_svg(modes, n_traces)}</div>
    <div class="legend">{legend}<span><span class="pii">&lt;EMAIL_1&gt;</span> PII replaced locally</span></div>
    {meters}
  </section>"""
        modes_html = "".join(_mode_section(m, n_traces, traces_by_id) for m in modes)
        modes_block = f"""
  <section class="sec">
    <div class="sec-h row"><div><h2>Failure modes</h2><p>Ordered by severity, then affected traces.</p></div>
      <button class="btn" id="expand" type="button">Expand excerpts</button></div>
    <div class="modes">{modes_html}</div>
  </section>"""
    else:
        distribution = f'<section class="sec">{meters}</section>'
        modes_block = """
  <section class="sec empty">
    <h2>No failure modes found</h2>
    <p>Deterministic detectors and LLM discovery didn't flag anything in this sample.
    Import more traces or add a policy file for sharper semantic checks.</p>
  </section>"""

    arrow = _icon("arrow", "flow-arrow")
    flow_steps = [
        ("autoeval generate", "Turn accepted modes into a regression set and checks.yaml"),
        ("autoeval calibrate", "Blind-label traces, measure judge TPR/TNR on held-out"),
        ("autoeval replay --step", "Re-run the decision step on a new prompt: fixed, broke, flaky"),
    ]
    flow = arrow.join(f'<div class="step"><code>{_e(c)}</code><span>{_e(d)}</span></div>' for c, d in flow_steps)

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scan {_e(summary.scan_id)} · autoeval</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 20 20'%3E%3Crect x='1' y='1' width='18' height='18' rx='5' fill='%231b4ed8'/%3E%3Cpath d='M5.5 10.5l3 3 6-7' stroke='%23fff' stroke-width='1.9' fill='none' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E">
<script>{_HEAD_JS}</script>
<style>{_CSS}</style>
</head>
<body>
<div class="sheet">
  <header class="top">
    <div class="brand">{_MARK}<span>autoeval</span><span class="crumb-sep">/</span><span class="crumb">Scan report</span></div>
    <button class="icon-btn" id="theme" type="button" aria-label="Toggle light or dark theme" title="Toggle theme">{_icon("contrast")}</button>
  </header>

  <section class="title">
    <h1>{_e(title)}</h1>
    <div class="meta">{meta}</div>
  </section>

  <div class="ledger">{ledger}</div>
  {distribution}
  {modes_block}

  <section class="sec flow-sec">
    <div class="sec-h"><h2>Next</h2></div>
    <div class="flow">{flow}</div>
  </section>

  <footer>Generated by autoeval · local-first · all trace content shown is redacted</footer>
</div>
<script>{_BODY_JS}</script>
</body>
</html>
"""
    output_path.write_text(doc, encoding="utf-8")
    return output_path


# ---------------------------------------------------------------------------
# Theme tokens, CSS and JS
# ---------------------------------------------------------------------------

_LIGHT = {
    "background": "#fcfcfc",
    "card": "#ffffff",
    "muted": "#fafafa",
    "foreground": "#27272a",
    "muted-foreground": "#71717b",
    "border": "#e4e4e7",
    "border-strong": "#d4d4d8",
    "primary": "#1b4ed8",
    "primary-foreground": "#ffffff",
    "success": "#10b981",
    "success-surface": "rgba(16,185,129,0.10)",
    "destructive": "#fb2c36",
    "destructive-surface": "rgba(251,44,54,0.08)",
    "warning": "#0d9488",
    "warning-surface": "rgba(13,148,136,0.10)",
    "code-background": "#f4f4f5",
}
_DARK = {
    "background": "#000000",
    "card": "#111111",
    "muted": "#0a0a0a",
    "foreground": "#f5f5f5",
    "muted-foreground": "#818181",
    "border": "#1e1e21",
    "border-strong": "#2e2e33",
    "primary": "#346bf1",
    "primary-foreground": "#ffffff",
    "success": "#10b981",
    "success-surface": "rgba(16,185,129,0.12)",
    "destructive": "#fb414a",
    "destructive-surface": "rgba(251,65,74,0.12)",
    "warning": "#2dd4bf",
    "warning-surface": "rgba(45,212,191,0.12)",
    "code-background": "#111111",
}


def _tokens(values: dict[str, str], scheme: str) -> str:
    return "".join(f"--{k}:{v};" for k, v in values.items()) + f"color-scheme:{scheme};"


_HEAD_JS = r"""
(function(){
  var t=new URLSearchParams(location.search).get("theme");
  if(t!=="light"&&t!=="dark"){try{t=localStorage.getItem("autoeval.report.theme");}catch(e){t=null;}}
  if(t==="light"||t==="dark")document.documentElement.setAttribute("data-theme",t);
})();
"""

_BODY_JS = r"""
(function(){
  var root=document.documentElement, key="autoeval.report.theme";
  document.getElementById("theme").onclick=function(){
    var cur=root.getAttribute("data-theme");
    var dark=cur?cur==="dark":matchMedia("(prefers-color-scheme: dark)").matches;
    var next=dark?"light":"dark";
    root.setAttribute("data-theme",next);
    try{localStorage.setItem(key,next);}catch(e){}
  };
  var ex=document.getElementById("expand");
  if(ex) ex.onclick=function(){
    var all=[].slice.call(document.querySelectorAll("details.excerpt"));
    var open=all.some(function(d){return !d.open;});
    all.forEach(function(d){d.open=open;});
    ex.textContent=open?"Collapse excerpts":"Expand excerpts";
  };
})();
"""

_CSS = (
    ":root,:root[data-theme=light]{" + _tokens(_LIGHT, "light") + "}"
    "@media (prefers-color-scheme:dark){:root:not([data-theme=light]){" + _tokens(_DARK, "dark") + "}}"
    ":root[data-theme=dark]{" + _tokens(_DARK, "dark") + "}"
    + r"""
:root{
  --radius:6px;
  --font-sans:ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI Variable Text","Segoe UI",system-ui,sans-serif;
  --font-mono:ui-monospace,"Cascadia Code","JetBrains Mono","SFMono-Regular",Consolas,monospace;
}
*{box-sizing:border-box}
html,body{margin:0}
body{background:var(--background);color:var(--foreground);font:14px/1.55 var(--font-sans);-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
::selection{background:color-mix(in srgb,var(--primary) 24%,transparent);color:var(--foreground)}
*{scrollbar-width:thin;scrollbar-color:var(--border-strong) transparent}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-thumb{background:var(--border-strong);border-radius:10px;border:3px solid transparent;background-clip:content-box}
:focus{outline:none}
:focus-visible{outline:2px solid var(--primary);outline-offset:2px;border-radius:4px}
h1,h2,h3,h4{margin:0;font-weight:600;letter-spacing:-0.01em}
p{margin:0}
code,.mono{font-family:var(--font-mono)}
.faint{color:var(--muted-foreground)}
.sep{color:var(--border-strong);padding:0 8px}
.i{width:16px;height:16px;flex:none;fill:none;stroke:currentColor;stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round}

.sheet{max-width:960px;margin:0 auto;padding:0 32px 48px}
.top{display:flex;align-items:center;justify-content:space-between;height:52px;border-bottom:1px solid var(--border)}
.brand{display:flex;align-items:center;gap:8px;font-weight:600}
.mark{width:20px;height:20px;display:block}
.crumb-sep{color:var(--border-strong);font-weight:400}
.crumb{color:var(--muted-foreground);font-weight:500}
.icon-btn{width:30px;height:30px;display:grid;place-items:center;border:0;border-radius:var(--radius);background:none;color:var(--muted-foreground);cursor:pointer}
.icon-btn:hover{background:var(--muted);color:var(--foreground)}
.btn{display:inline-flex;align-items:center;height:30px;padding:0 12px;font:500 13px var(--font-sans);color:var(--foreground);background:var(--card);border:1px solid var(--border-strong);border-radius:var(--radius);cursor:pointer;white-space:nowrap}
.btn:hover{background:var(--muted)}

.title{padding:36px 0 24px}
h1{font-size:28px;line-height:1.2;letter-spacing:-0.02em}
.meta{display:flex;flex-wrap:wrap;align-items:baseline;row-gap:4px;margin-top:10px;font-size:13.5px;color:var(--muted-foreground);font-variant-numeric:tabular-nums}
.meta b{color:var(--foreground);font-weight:600}

.ledger{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));border-top:1px solid var(--border);border-bottom:1px solid var(--border)}
.cell{padding:16px 18px;border-left:1px solid var(--border);min-width:0}
.cell:first-child{border-left:0;padding-left:0}
.cell-l{font-size:13px;color:var(--muted-foreground)}
.cell-v{font-size:24px;font-weight:600;letter-spacing:-0.02em;line-height:1.2;margin-top:4px;font-variant-numeric:tabular-nums}
.cell-s{font-size:12.5px;color:var(--muted-foreground);margin-top:2px}

.sec{padding:32px 0;border-bottom:1px solid var(--border)}
.sec-h{margin-bottom:16px}
.sec-h.row{display:flex;justify-content:space-between;align-items:flex-end;gap:16px}
.sec-h h2{font-size:16px}
.sec-h p{font-size:13px;color:var(--muted-foreground);margin-top:2px}

.chart-wrap{overflow-x:auto}
.chart{display:block;width:100%;min-width:600px;height:auto}
.c-label{font:13px var(--font-sans);fill:var(--foreground)}
.c-count{font:12.5px var(--font-sans);fill:var(--muted-foreground);font-variant-numeric:tabular-nums}
.c-n{font-weight:600;fill:var(--foreground)}
.c-track{fill:var(--muted)}
.c-bar.code{fill:var(--primary)}
.c-bar.llm{fill:var(--warning)}
.c-bar.mixed{fill:var(--muted-foreground)}
.c-rule{stroke:var(--border);stroke-width:1}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;margin-top:14px;font-size:12.5px;color:var(--muted-foreground)}
.legend span{display:inline-flex;align-items:center;gap:7px}
.sw{width:10px;height:10px;border-radius:2px;display:inline-block}
.sw.code{background:var(--primary)} .sw.llm{background:var(--warning)} .sw.mixed{background:var(--muted-foreground)}

.meters{display:grid;grid-template-columns:1fr 1fr;column-gap:48px;margin-top:24px;padding-top:16px;border-top:1px solid var(--border)}
.meter-l{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;font-size:13px;color:var(--muted-foreground);margin-bottom:8px;font-variant-numeric:tabular-nums}
.meter-l b{color:var(--foreground);font-weight:600}
.track{height:4px;background:var(--muted);border-radius:2px;overflow:hidden}
.track i{display:block;height:100%;border-radius:2px}
.track i.ok{background:var(--success)} .track i.spend{background:var(--primary)} .track i.over{background:var(--destructive)}

.modes{border-top:1px solid var(--border)}
.mode{padding:24px 0;border-bottom:1px solid var(--border)}
.mode:last-child{border-bottom:0;padding-bottom:0}
.mode-h{display:flex;justify-content:space-between;align-items:flex-start;gap:16px}
.mode-h h3{font-size:16px;line-height:1.4}
.badges{display:flex;gap:6px;flex:none;align-items:center}
.prov,.sev,.status{display:inline-flex;align-items:center;gap:6px;height:22px;padding:0 7px;border-radius:4px;font-size:12.5px;font-weight:500;white-space:nowrap}
.prov{font-family:var(--font-mono);font-weight:400;color:var(--muted-foreground);border:1px solid var(--border)}
.prov i{width:8px;height:8px;border-radius:2px;background:var(--primary)}
.prov.llm i{background:var(--warning)} .prov.mixed i{background:var(--muted-foreground)}
.sev.high{color:var(--destructive);background:var(--destructive-surface)}
.sev.medium{color:var(--warning);background:var(--warning-surface)}
.sev.low{color:var(--muted-foreground);background:var(--muted)}
.status{color:var(--muted-foreground);border:1px solid var(--border)}
.status.s-accepted{color:var(--success);background:var(--success-surface);border-color:transparent}
.mode-stats{display:flex;flex-wrap:wrap;align-items:center;gap:6px 16px;margin-top:8px;font-size:13px;color:var(--muted-foreground);font-variant-numeric:tabular-nums}
.mode-stats b{color:var(--foreground);font-weight:600}
.mode-stats .mono{font-size:12.5px}
.minibar{width:120px;height:4px;background:var(--muted);border-radius:2px;overflow:hidden}
.minibar i{display:block;height:100%;background:var(--primary)}
.minibar i.llm{background:var(--warning)} .minibar i.mixed{background:var(--muted-foreground)}
.desc{margin-top:12px;max-width:68ch}
.mode h4{font-size:13px;color:var(--foreground);margin:18px 0 8px}
.evidence{background:var(--code-background);border-radius:var(--radius);font:12.5px/1.6 var(--font-mono);overflow:hidden}
.evidence p{padding:9px 14px;white-space:pre-wrap;word-break:break-word}
.evidence p+p{border-top:1px solid var(--border)}
.ev-more{border-top:1px solid var(--border)}
.ev-more summary{cursor:pointer;padding:7px 14px;font:500 12.5px var(--font-sans);color:var(--primary)}
.ev-more p{border-top:1px solid var(--border)}
.qs{margin:0;padding-left:18px;max-width:68ch}
.qs li{margin:3px 0}
.qs li::marker{color:var(--muted-foreground)}
.ans{display:block;color:var(--success);font-size:13px}
.excerpts{display:flex;flex-direction:column;gap:6px}
.excerpt{border:1px solid var(--border);border-radius:var(--radius);background:var(--card)}
.excerpt summary{list-style:none;cursor:pointer;display:flex;align-items:center;gap:8px;padding:8px 12px;font-size:13px;color:var(--muted-foreground);font-variant-numeric:tabular-nums}
.excerpt summary::-webkit-details-marker{display:none}
.excerpt summary:hover{background:var(--muted)}
.excerpt .chev{color:var(--muted-foreground);transition:transform .14s}
.excerpt[open] .chev{transform:rotate(90deg)}
.ex-meta{display:flex;flex-wrap:wrap;align-items:baseline}
.ex-id{font-family:var(--font-mono);color:var(--foreground);font-weight:500}
.pii-n{color:var(--warning)}
.cap{font-family:var(--font-mono);font-size:12.5px;color:var(--muted-foreground)}
.cap.ok{color:var(--success)}
.ex-body{border-top:1px solid var(--border);padding:10px 14px 12px;display:flex;flex-direction:column;gap:8px;max-height:440px;overflow:auto}
.ex-row{display:grid;grid-template-columns:28px 76px minmax(0,1fr);gap:10px;font-size:13px}
.ex-step{font:12.5px var(--font-mono);color:var(--muted-foreground);padding-top:1px;font-variant-numeric:tabular-nums}
.ex-r{color:var(--muted-foreground);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ex-r.r-user{color:var(--foreground);font-weight:500}
.ex-r.r-assistant{color:var(--primary);font-weight:500}
.ex-r.err{color:var(--destructive)}
.ex-c{white-space:pre-wrap;word-break:break-word;max-width:68ch}
.ex-c.code{font:12.5px/1.55 var(--font-mono);color:var(--muted-foreground);background:var(--code-background);padding:4px 8px;border-radius:4px;max-width:none}
.ex-c.code b{color:var(--foreground);font-weight:600}
.ex-c.err{color:var(--destructive);background:var(--destructive-surface)}
.pii{font:500 12.5px var(--font-mono);color:var(--warning);background:var(--warning-surface);padding:0 4px;border-radius:3px;white-space:nowrap}
.more{font-size:13px;color:var(--muted-foreground);margin-top:8px}
.empty h2{font-size:16px}
.empty p{color:var(--muted-foreground);max-width:60ch;margin-top:6px}

.flow-sec{border-bottom:0}
.flow{display:flex;align-items:flex-start;gap:14px}
.step{flex:1;min-width:0;display:flex;flex-direction:column;gap:6px}
.step code{display:block;font-size:13px;color:var(--foreground);background:var(--code-background);border:1px solid var(--border);border-radius:var(--radius);padding:6px 10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.step span{font-size:13px;color:var(--muted-foreground)}
.flow-arrow{color:var(--border-strong);margin-top:8px}
footer{padding-top:16px;border-top:1px solid var(--border);font-size:12.5px;color:var(--muted-foreground)}

@media (max-width:860px){
  .ledger{grid-template-columns:repeat(2,minmax(0,1fr));gap:1px;background:var(--border)}
  .cell,.cell:first-child{border-left:0;padding:14px 16px;background:var(--background)}
  .meters{grid-template-columns:1fr;row-gap:16px}
  .flow{flex-direction:column}
  .flow-arrow{transform:rotate(90deg);margin:0}
}
@media (max-width:640px){
  .sheet{padding:0 16px 40px}
  h1{font-size:23px}
  .title{padding:26px 0 18px}
  .mode-h{flex-direction:column;gap:8px}
  .ex-row{grid-template-columns:24px 64px minmax(0,1fr)}
}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
@media print{.icon-btn,.btn{display:none}.excerpt{break-inside:avoid}.chart-wrap{overflow:visible}}
"""
)
