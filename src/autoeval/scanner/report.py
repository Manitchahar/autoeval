"""Static, self-contained HTML scan report (`.autoeval/reports/scan_latest.html`).

Zero external assets: inline CSS + a few lines of vanilla JS, safe to open
offline, attach to a PR, or archive. Only redacted trace content is rendered.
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
_PROVENANCE = {
    "deterministic": ("CODE", "code", "Found by $0 deterministic Python detectors"),
    "llm": ("LLM", "llm", "Found by LLM failure discovery on redacted traces"),
    "mixed": ("CODE + LLM", "mixed", "Confirmed by both deterministic detectors and LLM discovery"),
}
_PII_RE = re.compile(r"&lt;([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*_\d+)&gt;")
_MAX_EXCERPTS = 3
_MAX_TEXT = 900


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


def _pct(n: float, d: float) -> float:
    return 0.0 if not d else max(0.0, min(100.0, 100.0 * n / d))


def _fmt_dt(dt: datetime) -> str:
    try:
        return dt.strftime("%b %d, %Y · %H:%M UTC").replace(" 0", " ")
    except (ValueError, AttributeError):
        return str(dt)


def _usd(v: float) -> str:
    return f"${v:.4f}" if 0 < v < 0.01 else f"${v:.2f}"


def _rank_modes(modes: list[FailureMode]) -> list[FailureMode]:
    live = [m for m in modes if m.status not in ("dropped", "merged")]
    return sorted(live, key=lambda m: (_SEV_RANK.get(m.severity, 3), -len(set(m.trace_ids)), m.name))


# ---------------------------------------------------------------------------
# Trace excerpts
# ---------------------------------------------------------------------------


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
            rows.append(_row("result" if not err else "error", m.step_index, _rich(m.content, 400), code=True, err=err))
            continue
        if m.content:
            rows.append(_row(m.role, m.step_index, _rich(m.content)))
        elif m.role == "assistant" and not m.tool_calls:
            rows.append(_row(m.role, m.step_index, '<span class="faint">(empty response)</span>'))
        for tc in m.tool_calls:
            rows.append(
                _row("call", m.step_index, f'<b>{_e(tc.name)}</b>({_json_inline(tc.arguments)})', code=True)
            )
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
    meta = [
        f'<span class="mono">{_e(trace.trace_id)}</span>',
        f"{m.total_latency_ms / 1000:.2f}s" if m.total_latency_ms else "",
        f"{m.total_tokens or (m.input_tokens + m.output_tokens):,} tok" if (m.total_tokens or m.input_tokens) else "",
        f'<span class="pii-n">{trace.pii_redacted_count} PII redacted</span>' if trace.pii_redacted_count else "",
        '<span class="cap ok">replay-ready</span>' if trace.capabilities.can_replay_step else '<span class="cap">eval-only</span>',
    ]
    return (
        f'<details class="excerpt"><summary><span class="chev">›</span>{" · ".join(x for x in meta if x)}</summary>'
        f'<div class="ex-body">{"".join(rows) or "<div class=faint>Empty trace.</div>"}</div></details>'
    )


def _row(role: str, step: int | None, body: str, *, code: bool = False, err: bool = False) -> str:
    cls = "ex-c code" if code else "ex-c"
    if err:
        cls += " err"
    rcls = f"ex-r {_e(role)}" + (" err" if err else "")
    return (
        f'<div class="ex-row"><span class="ex-step">#{_e(step if step is not None else "–")}</span>'
        f'<span class="{rcls}">{_e(role)}</span><div class="{cls}">{body}</div></div>'
    )


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _mode_card(idx: int, mode: FailureMode, n_traces: int, traces_by_id: dict[str, CanonicalTrace]) -> str:
    affected = sorted(set(mode.trace_ids))
    share = _pct(len(affected), n_traces)
    prov_label, prov_cls, prov_tip = _PROVENANCE.get(mode.source, (mode.source.upper(), "code", ""))
    quotes = "".join(f"<blockquote>{_rich(q, 320)}</blockquote>" for q in mode.sample_quotes[:3] if q)
    questions = ""
    if mode.clarifying_questions:
        items = []
        for q in mode.clarifying_questions[:3]:
            ans = mode.clarifying_answers.get(q)
            items.append(
                f"<li>{_e(q)}" + (f'<span class="ans">→ {_e(ans)}</span>' if ans else "") + "</li>"
            )
        questions = f'<div class="sub-h">Clarifying questions</div><ul class="qs">{"".join(items)}</ul>'
    picked = [traces_by_id[t] for t in affected if t in traces_by_id][:_MAX_EXCERPTS]
    excerpts = "".join(_excerpt(t) for t in picked)
    more = len(affected) - len(picked)
    status = (
        f'<span class="status {mode.status}">{_e(mode.status)}</span>' if mode.status != "pending" else ""
    )
    suggested = (
        f'<span class="kv"><span class="k">suggested check</span><span class="mono">{_e(mode.suggested_check_type)}</span></span>'
        if mode.suggested_check_type
        else ""
    )
    return f"""
<article class="mode sev-{_e(mode.severity)}" id="{_e(mode.mode_id)}">
  <div class="mode-rank num">{idx:02d}</div>
  <div class="mode-main">
    <header class="mode-h">
      <h3>{_e(mode.name)}</h3>
      <div class="tags">
        <span class="sev {_e(mode.severity)}">{_e(mode.severity.upper())}</span>
        <span class="prov {prov_cls}" title="{_e(prov_tip)}">{_e(prov_label)}</span>{status}
      </div>
    </header>
    <div class="freq">
      <div class="bar"><i style="width:{share:.1f}%"></i></div>
      <div class="freq-l num"><b>{len(affected)}</b> / {n_traces} traces <span class="faint">· {share:.0f}%</span></div>
    </div>
    <p class="desc">{_e(mode.description)}</p>
    {f'<div class="sub-h">Evidence</div><div class="quotes">{quotes}</div>' if quotes else ""}
    {questions}
    <div class="mode-f">
      <span class="kv"><span class="k">mode id</span><span class="mono">{_e(mode.mode_id)}</span></span>
      {suggested}
    </div>
    {f'<div class="sub-h">Redacted trace excerpts</div><div class="excerpts">{excerpts}</div>' if excerpts else ""}
    {f'<div class="more faint">+ {more} more affected trace{"s" if more != 1 else ""}</div>' if more > 0 else ""}
  </div>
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

    kpis = [
        ("Traces scanned", f"{n_traces:,}", f"{len(affected_all):,} with ≥1 failure" if modes else "no failures flagged"),
        ("Failure modes", f"{len(modes):,}", f"{n_high} high severity" if modes else "—"),
        ("Deterministic findings", f"{summary.deterministic_findings:,}", "$0 · Python detectors"),
        ("LLM findings", f"{summary.llm_findings:,}", f"{_usd(summary.llm_cost_usd)} spent"),
        ("PII fields redacted", f"{pii_total:,}", "before any LLM call"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-l">{_e(lbl)}</div><div class="kpi-v num">{_e(v)}</div>'
        f'<div class="kpi-s">{_e(s)}</div></div>'
        for lbl, v, s in kpis
    )

    if modes:
        modes_html = "".join(_mode_card(i + 1, m, n_traces, traces_by_id) for i, m in enumerate(modes))
    else:
        modes_html = (
            '<div class="empty"><div class="empty-t">No failure modes found</div>'
            "<p>Deterministic detectors and LLM discovery didn't flag anything in this sample. "
            "Import more traces or add a policy file for sharper semantic checks.</p></div>"
        )

    toc = "".join(
        f'<a href="#{_e(m.mode_id)}"><span class="dot {_e(m.severity)}"></span><span class="toc-n">{_e(m.name)}</span>'
        f'<span class="num faint">{len(set(m.trace_ids))}</span></a>'
        for m in modes
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>autoeval · scan {_e(summary.scan_id)}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="brand"><span class="mark"><svg viewBox="0 0 24 24"><path d="M5 13l4.5 4.5L19 7"/></svg></span>autoeval<span class="slash">/</span><span class="muted">scan report</span></div>
    <button class="ghost" id="theme" type="button" aria-label="Toggle theme">◐</button>
  </header>

  <section class="hero">
    <div class="eyebrow">Production failure scan</div>
    <h1>{len(modes)} failure mode{"s" if len(modes) != 1 else ""} across {n_traces:,} trace{"s" if n_traces != 1 else ""}</h1>
    <div class="meta">
      <span>{_e(_fmt_dt(summary.created_at))}</span>
      <span class="sep"></span><span>harness <b class="mono">{_e(summary.harness_used)}</b></span>
      <span class="sep"></span><span>scan <b class="mono">{_e(summary.scan_id)}</b></span>
    </div>
    <div class="meters">
      <div class="meter">
        <div class="meter-l"><span>LLM spend vs budget</span><span class="num"><b>{_usd(summary.llm_cost_usd)}</b> / {_usd(summary.budget_usd)}</span></div>
        <div class="bar thin {"over" if summary.llm_cost_usd > summary.budget_usd else ""}"><i style="width:{spend_pct:.1f}%"></i></div>
      </div>
      <div class="meter">
        <div class="meter-l"><span>Replay capability</span><span class="num"><b>{replay_ready}</b> / {n_loaded} replay-ready · {eval_only} eval-only</span></div>
        <div class="bar thin split"><i class="ok" style="width:{replay_pct:.1f}%"></i><i class="rest" style="width:{100 - replay_pct:.1f}%"></i></div>
      </div>
    </div>
  </section>

  <section class="kpis">{kpi_html}</section>

  <div class="cols">
    <main>
      <div class="sec-h"><h2>Ranked failure modes</h2><span class="faint">severity, then affected traces</span>
        {'<button class="ghost sm" id="expand" type="button">Expand excerpts</button>' if modes else ""}</div>
      <div class="modes">{modes_html}</div>
    </main>
    <aside>
      {f'<nav class="toc"><div class="toc-h">Modes</div>{toc}</nav>' if modes else ""}
      <div class="next">
        <div class="toc-h">Next steps</div>
        <ol>
          <li><code>autoeval generate</code><span>Turn accepted modes into a regression set + <span class="mono">checks.yaml</span></span></li>
          <li><code>autoeval calibrate</code><span>Blind-label traces, measure judge TPR/TNR on held-out</span></li>
          <li><code>autoeval replay --step</code><span>Re-run the decision step on your new prompt: fixed / broke / flaky</span></li>
        </ol>
      </div>
      <div class="legend">
        <div><span class="prov code">CODE</span> deterministic, $0, reproducible</div>
        <div><span class="prov llm">LLM</span> semantic, from redacted traces</div>
        <div><span class="pii">&lt;EMAIL_1&gt;</span> PII replaced locally</div>
      </div>
    </aside>
  </div>
  <footer>Generated by autoeval · local-first · trace content shown is redacted</footer>
</div>
<script>
(function(){{
  var root=document.documentElement, key="autoeval.report.theme";
  try{{var t=localStorage.getItem(key); if(t) root.dataset.theme=t;}}catch(e){{}}
  document.getElementById("theme").onclick=function(){{
    var dark = root.dataset.theme ? root.dataset.theme==="dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try{{localStorage.setItem(key, root.dataset.theme);}}catch(e){{}}
  }};
  var ex=document.getElementById("expand");
  if(ex) ex.onclick=function(){{
    var all=[].slice.call(document.querySelectorAll("details.excerpt"));
    var open=all.some(function(d){{return !d.open;}});
    all.forEach(function(d){{d.open=open;}});
    ex.textContent = open ? "Collapse excerpts" : "Expand excerpts";
  }};
}})();
</script>
</body>
</html>
"""
    output_path.write_text(doc, encoding="utf-8")
    return output_path


_CSS = r"""
:root{
  --font:"Inter","Segoe UI Variable Text","Segoe UI",-apple-system,BlinkMacSystemFont,system-ui,sans-serif;
  --mono:"JetBrains Mono","Cascadia Code","SF Mono",ui-monospace,Menlo,Consolas,monospace;
  --bg:#f6f7f9;--panel:#fff;--sunken:#f1f3f6;--border:#e3e6eb;--border-2:#d4d8df;
  --text:#14161b;--text-2:#4f5663;--text-3:#8a909c;
  --accent:#4f55d4;--accent-bg:rgba(79,85,212,.08);
  --high:#cf2f38;--high-bg:rgba(207,47,56,.08);--high-line:rgba(207,47,56,.28);
  --med:#b06700;--med-bg:rgba(176,103,0,.09);--med-line:rgba(176,103,0,.28);
  --low:#4b6584;--low-bg:rgba(75,101,132,.09);--low-line:rgba(75,101,132,.26);
  --ok:#12804d;--ok-bg:rgba(18,128,77,.08);
  --pii:#7347d1;--pii-bg:rgba(115,71,209,.08);
  --bar:#cfd4dc;color-scheme:light;
}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){
  --bg:#09090b;--panel:#0f0f12;--sunken:#151519;--border:#222228;--border-2:#2d2d34;
  --text:#ececf0;--text-2:#a3a3ad;--text-3:#6d6d77;--accent:#8b93ff;--accent-bg:rgba(139,147,255,.12);
  --high:#ff6369;--high-bg:rgba(255,99,105,.11);--high-line:rgba(255,99,105,.32);
  --med:#f5b74f;--med-bg:rgba(245,183,79,.1);--med-line:rgba(245,183,79,.3);
  --low:#93a8c4;--low-bg:rgba(147,168,196,.1);--low-line:rgba(147,168,196,.28);
  --ok:#3dd68c;--ok-bg:rgba(61,214,140,.1);--pii:#c4a7ff;--pii-bg:rgba(196,167,255,.12);--bar:#2d2d34;color-scheme:dark;}}
:root[data-theme=dark]{
  --bg:#09090b;--panel:#0f0f12;--sunken:#151519;--border:#222228;--border-2:#2d2d34;
  --text:#ececf0;--text-2:#a3a3ad;--text-3:#6d6d77;--accent:#8b93ff;--accent-bg:rgba(139,147,255,.12);
  --high:#ff6369;--high-bg:rgba(255,99,105,.11);--high-line:rgba(255,99,105,.32);
  --med:#f5b74f;--med-bg:rgba(245,183,79,.1);--med-line:rgba(245,183,79,.3);
  --low:#93a8c4;--low-bg:rgba(147,168,196,.1);--low-line:rgba(147,168,196,.28);
  --ok:#3dd68c;--ok-bg:rgba(61,214,140,.1);--pii:#c4a7ff;--pii-bg:rgba(196,167,255,.12);--bar:#2d2d34;color-scheme:dark;}
*{box-sizing:border-box}
html,body{margin:0}
body{background:var(--bg);color:var(--text);font:14px/1.55 var(--font);-webkit-font-smoothing:antialiased}
.wrap{max-width:1160px;margin:0 auto;padding:0 32px 48px}
.mono,code{font-family:var(--mono);font-size:.88em}
.num{font-variant-numeric:tabular-nums}
.muted{color:var(--text-2)} .faint{color:var(--text-3)}
.top{display:flex;align-items:center;justify-content:space-between;height:60px;border-bottom:1px solid var(--border)}
.brand{display:flex;align-items:center;gap:9px;font-weight:600;letter-spacing:-.01em}
.brand .slash{color:var(--text-3);font-weight:400}
.mark{width:22px;height:22px;border-radius:6px;background:var(--text);display:grid;place-items:center}
.mark svg{width:14px;height:14px;stroke:var(--bg);stroke-width:3;fill:none;stroke-linecap:round;stroke-linejoin:round}
.ghost{border:1px solid var(--border);background:var(--panel);color:var(--text-2);border-radius:7px;height:28px;min-width:28px;padding:0 9px;cursor:pointer;font:500 12.5px var(--font)}
.ghost:hover{color:var(--text);border-color:var(--border-2)}
.ghost.sm{margin-left:auto}
.hero{padding:36px 0 26px}
.eyebrow{font-size:11.5px;font-weight:600;letter-spacing:.09em;text-transform:uppercase;color:var(--accent)}
h1{font-size:30px;line-height:1.15;letter-spacing:-.025em;margin:8px 0 12px;font-weight:650}
.meta{display:flex;flex-wrap:wrap;align-items:center;gap:10px;color:var(--text-2);font-size:13px}
.meta b{color:var(--text);font-weight:600}
.sep{width:3px;height:3px;border-radius:50%;background:var(--text-3)}
.meters{display:grid;grid-template-columns:1fr 1fr;gap:28px;margin-top:22px;max-width:820px}
.meter-l{display:flex;justify-content:space-between;gap:12px;font-size:12.5px;color:var(--text-2);margin-bottom:7px}
.meter-l b{color:var(--text)}
.bar{height:6px;background:var(--sunken);border-radius:4px;overflow:hidden;display:flex;gap:2px}
.bar i{display:block;height:100%;background:var(--accent);border-radius:3px}
.bar.thin{height:5px}
.bar.over i{background:var(--high)}
.bar.split i.ok{background:var(--ok)} .bar.split i.rest{background:var(--bar)}
.kpis{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));border:1px solid var(--border);border-radius:12px;background:var(--panel);overflow:hidden}
.kpi{padding:16px 18px;border-left:1px solid var(--border)}
.kpi:first-child{border-left:0}
.kpi-l{font-size:12px;color:var(--text-2);font-weight:500}
.kpi-v{font-size:28px;font-weight:650;letter-spacing:-.03em;line-height:1.15;margin-top:4px}
.kpi-s{font-size:11.5px;color:var(--text-3);margin-top:2px}
.cols{display:grid;grid-template-columns:minmax(0,1fr) 270px;gap:32px;margin-top:34px;align-items:start}
.sec-h{display:flex;align-items:baseline;gap:12px;margin-bottom:14px}
.sec-h h2{font-size:16px;margin:0;letter-spacing:-.01em;font-weight:620}
.sec-h .faint{font-size:12.5px}
.modes{display:flex;flex-direction:column;gap:12px}
.mode{display:grid;grid-template-columns:44px minmax(0,1fr);background:var(--panel);border:1px solid var(--border);border-radius:12px;overflow:hidden;position:relative}
.mode::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px}
.mode.sev-high::before{background:var(--high)} .mode.sev-medium::before{background:var(--med)} .mode.sev-low::before{background:var(--low)}
.mode-rank{font:600 12px var(--mono);color:var(--text-3);padding:19px 0 0 16px}
.mode-main{padding:16px 20px 18px 4px;min-width:0}
.mode-h{display:flex;justify-content:space-between;align-items:flex-start;gap:14px}
.mode-h h3{margin:0;font-size:15.5px;font-weight:620;letter-spacing:-.01em;line-height:1.35}
.tags{display:flex;gap:6px;flex:none}
.sev,.prov,.status{display:inline-flex;align-items:center;height:21px;padding:0 7px;border-radius:5px;font:700 10.5px/1 var(--font);letter-spacing:.06em;border:1px solid}
.sev.high{color:var(--high);background:var(--high-bg);border-color:var(--high-line)}
.sev.medium{color:var(--med);background:var(--med-bg);border-color:var(--med-line)}
.sev.low{color:var(--low);background:var(--low-bg);border-color:var(--low-line)}
.prov{font-family:var(--mono);font-weight:600;letter-spacing:.03em;color:var(--text-2);background:var(--sunken);border-color:var(--border-2)}
.prov.llm{color:var(--accent);background:var(--accent-bg);border-color:transparent}
.prov.mixed{color:var(--text);background:var(--sunken)}
.status{text-transform:uppercase;color:var(--text-2);border-color:var(--border-2)}
.status.accepted{color:var(--ok);background:var(--ok-bg);border-color:transparent}
.freq{display:flex;align-items:center;gap:12px;margin:12px 0 10px}
.freq .bar{flex:1;max-width:340px;height:6px}
.sev-high .freq .bar i{background:var(--high)} .sev-medium .freq .bar i{background:var(--med)} .sev-low .freq .bar i{background:var(--low)}
.freq-l{font-size:12.5px;color:var(--text-2);white-space:nowrap}
.freq-l b{color:var(--text)}
.desc{margin:0 0 4px;color:var(--text-2);font-size:13.5px;max-width:72ch}
.sub-h{font-size:10.5px;font-weight:650;letter-spacing:.08em;text-transform:uppercase;color:var(--text-3);margin:14px 0 6px}
.quotes{display:flex;flex-direction:column;gap:6px}
blockquote{margin:0;padding:6px 12px;border-left:2px solid var(--border-2);background:var(--sunken);border-radius:0 6px 6px 0;font:12.5px/1.55 var(--mono);color:var(--text)}
.qs{margin:0;padding-left:18px;color:var(--text-2);font-size:13px}
.qs li{margin:2px 0}
.ans{display:block;color:var(--ok);font-size:12.5px}
.mode-f{display:flex;flex-wrap:wrap;gap:16px;margin-top:12px}
.kv{display:inline-flex;gap:7px;align-items:baseline;font-size:12px}
.kv .k{color:var(--text-3)}
.excerpts{display:flex;flex-direction:column;gap:6px}
.excerpt{border:1px solid var(--border);border-radius:8px;background:var(--panel)}
.excerpt summary{list-style:none;cursor:pointer;padding:7px 11px;font-size:12px;color:var(--text-2);display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.excerpt summary::-webkit-details-marker{display:none}
.excerpt summary:hover{background:var(--sunken)}
.excerpt .chev{display:inline-block;transition:transform .15s;color:var(--text-3);font-size:14px;width:8px}
.excerpt[open] .chev{transform:rotate(90deg)}
.excerpt summary .mono{color:var(--text)}
.cap{font:600 10.5px var(--mono);padding:1px 6px;border-radius:4px;background:var(--sunken);color:var(--text-3)}
.cap.ok{color:var(--ok);background:var(--ok-bg)}
.pii-n{color:var(--pii)}
.ex-body{border-top:1px solid var(--border);padding:10px 12px;display:flex;flex-direction:column;gap:7px;max-height:420px;overflow:auto}
.ex-row{display:grid;grid-template-columns:28px 62px minmax(0,1fr);gap:8px;font-size:12.5px}
.ex-step{font:11px var(--mono);color:var(--text-3);padding-top:2px}
.ex-r{font:600 10.5px var(--mono);text-transform:uppercase;letter-spacing:.04em;color:var(--text-3);padding-top:2px;overflow:hidden;text-overflow:ellipsis}
.ex-r.assistant{color:var(--accent)} .ex-r.user{color:var(--text)} .ex-r.err{color:var(--high)}
.ex-c{white-space:pre-wrap;word-break:break-word}
.ex-c.code{font:11.5px/1.5 var(--mono);color:var(--text-2)}
.ex-c.code b{color:var(--text);font-weight:600}
.ex-c.err{color:var(--high)}
.pii{font:600 11px var(--mono);color:var(--pii);background:var(--pii-bg);padding:0 4px;border-radius:4px;white-space:nowrap}
.more{font-size:12px;margin-top:6px}
.empty{border:1px dashed var(--border-2);border-radius:12px;padding:36px;text-align:center;background:var(--panel)}
.empty-t{font-weight:600;font-size:15px}
.empty p{color:var(--text-2);max-width:460px;margin:6px auto 0;font-size:13px}
aside{position:sticky;top:20px;display:flex;flex-direction:column;gap:16px}
.toc,.next,.legend{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:12px}
.toc-h{font-size:10.5px;font-weight:650;letter-spacing:.08em;text-transform:uppercase;color:var(--text-3);margin:0 4px 8px}
.toc a{display:flex;align-items:center;gap:8px;padding:5px 6px;border-radius:6px;color:var(--text);text-decoration:none;font-size:12.5px}
.toc a:hover{background:var(--sunken)}
.toc-n{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dot{width:7px;height:7px;border-radius:2px;flex:none}
.dot.high{background:var(--high)} .dot.medium{background:var(--med)} .dot.low{background:var(--low)}
.next ol{margin:0;padding:0;list-style:none;counter-reset:s;display:flex;flex-direction:column;gap:10px}
.next li{counter-increment:s;display:grid;grid-template-columns:20px 1fr;gap:2px 8px;font-size:12px;color:var(--text-2)}
.next li::before{content:counter(s);grid-row:span 2;width:18px;height:18px;border-radius:50%;background:var(--sunken);border:1px solid var(--border-2);display:grid;place-items:center;font:600 10.5px var(--mono);color:var(--text-2)}
.next code{display:block;background:var(--sunken);border:1px solid var(--border);border-radius:6px;padding:5px 8px;color:var(--text);font-size:11.5px}
.next code::before{content:"$ ";color:var(--text-3)}
.legend{display:flex;flex-direction:column;gap:8px;font-size:12px;color:var(--text-2)}
.legend .prov{margin-right:6px}
footer{margin-top:40px;padding-top:16px;border-top:1px solid var(--border);font-size:12px;color:var(--text-3)}
@media (max-width:980px){.cols{grid-template-columns:1fr}aside{position:static}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.kpi{border-left:0;border-top:1px solid var(--border)}.meters{grid-template-columns:1fr}}
.cols>main{min-width:0}
@media (max-width:640px){
  .wrap{padding:0 16px 40px}h1{font-size:23px}.hero{padding:26px 0 20px}
  .kpis{grid-template-columns:1fr 1fr}.kpi{padding:13px 14px}.kpi-v{font-size:23px}
  .meter-l{flex-wrap:wrap;gap:2px 12px}
  .sec-h{flex-wrap:wrap}.ghost.sm{margin-left:0}
  .mode{grid-template-columns:1fr}.mode-rank{padding:14px 0 0 16px}.mode-main{padding:6px 14px 16px 16px}
  .mode-h{flex-direction:column;gap:8px}.freq{flex-wrap:wrap}.freq .bar{max-width:none;flex-basis:100%}
  .ex-row{grid-template-columns:24px 54px minmax(0,1fr)}
}
@media print{aside .toc,.ghost{display:none}.excerpt{break-inside:avoid}}
"""
