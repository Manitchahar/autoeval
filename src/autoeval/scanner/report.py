"""Static, self-contained HTML scan report (`.autoeval/reports/scan_latest.html`).

Zero external assets: inline CSS, inline SVG and a few lines of vanilla JS, so
the file is safe to open offline, attach to a PR, or archive. Only redacted
trace content is rendered.

Layout: a master-detail workbench that shares its chrome with the calibration
UI. A 48px top bar carries the brand mark, scan metadata pills and the theme
toggle. Below it, a 380px master list shows every failure mode at once
(severity dot, a title that wraps to two lines, exact count, provenance tag
and an honestly scaled density bar), and the detail inspector on the right shows one mode at a time: evidence,
redacted trace excerpts, clarifying questions and next steps. Light/dark
follows the OS, `?theme=light|dark`, or the in-page toggle.
"""

from __future__ import annotations

import html
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autoeval.models import CanonicalTrace, FailureMode, ScanSummary

_SEV_RANK = {"high": 0, "medium": 1, "low": 2}
_SEV_LABEL = {"high": "High", "medium": "Medium", "low": "Low"}
# source -> (label, tooltip)
_PROVENANCE = {
    "deterministic": ("code", "Found by $0 deterministic Python detectors"),
    "llm": ("llm", "Found by LLM failure discovery on redacted traces"),
    "mixed": ("code + llm", "Confirmed by both deterministic detectors and LLM discovery"),
}
_PII_RE = re.compile(r"&lt;([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*_\d+)&gt;")
_MAX_EXCERPTS = 3  # shown immediately in the detail pane
_MAX_EMBED = 15  # embedded per mode; the rest sit behind a "Show N more" toggle
_MAX_TEXT = 900
_MAX_QUOTES = 4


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
        if dt.tzinfo is not None:
            dt = dt.astimezone(UTC)
        # Unpadded day, zero-padded 24h clock: "Dec 9, 2026 · 00:27 UTC".
        return f"{dt.strftime('%b')} {dt.day}, {dt.strftime('%Y · %H:%M')} UTC"
    except (ValueError, AttributeError):
        return str(dt)


def _usd(v: float) -> str:
    return f"${v:.4f}" if 0 < v < 0.01 else f"${v:.2f}"


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _rank_modes(modes: list[FailureMode]) -> list[FailureMode]:
    live = [m for m in modes if m.status not in ("dropped", "merged")]
    return sorted(live, key=lambda m: (_SEV_RANK.get(m.severity, 3), -len(set(m.trace_ids)), m.name))


def _prov(mode: FailureMode) -> tuple[str, str]:
    return _PROVENANCE.get(mode.source, (str(mode.source), ""))


def _sev(mode: FailureMode) -> str:
    return mode.severity if mode.severity in _SEV_RANK else "low"


def _dom_id(mode: FailureMode, idx: int) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", mode.mode_id).strip("-")
    return f"m{idx}-{slug}" if slug else f"m{idx}"


# ---------------------------------------------------------------------------
# Icons (16px, stroke 1.6), matching calibrate.html
# ---------------------------------------------------------------------------

_ICON_PATHS = {
    "chev": '<path d="m9 6 6 6-6 6"/>',
    "arrow": '<path d="M5 12h14M13 6l6 6-6 6"/>',
    "sun": (
        '<circle cx="12" cy="12" r="4"/><path d="M12 2.5v2m0 15v2M4.6 4.6 6 6m12 12 1.4 1.4'
        'M2.5 12h2m15 0h2M4.6 19.4 6 18M18 6l1.4-1.4"/>'
    ),
    "moon": '<path d="M20 13.5A8 8 0 1 1 10.5 4a6.5 6.5 0 0 0 9.5 9.5z"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "copy": (
        '<rect x="8" y="8" width="12" height="12" rx="2"/>'
        '<path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/>'
    ),
    "inbox": (
        '<path d="M3 13h5l1.5 2.5h5L16 13h5"/>'
        '<path d="M5.5 5h13L21 13v5a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1v-5z"/>'
    ),
}


def _icon(name: str, cls: str = "") -> str:
    return f'<svg class="i {cls}" viewBox="0 0 24 24" aria-hidden="true">{_ICON_PATHS[name]}</svg>'


_MARK = (
    '<svg class="mark" viewBox="0 0 20 20" aria-hidden="true">'
    '<rect x="1" y="1" width="18" height="18" rx="5" fill="var(--foreground)"/>'
    '<path d="M5.5 10.5l3 3 6-7" stroke="var(--background)" stroke-width="1.9" fill="none" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)


# ---------------------------------------------------------------------------
# Trace excerpts
# ---------------------------------------------------------------------------


def _row(label: str, cls: str, body: str, *, code: bool = False, err: bool = False) -> str:
    ccls = "ex-c code" if code else "ex-c"
    rcls = f"ex-r r-{cls}"
    if err:
        ccls += " err"
        rcls += " err"
    return f'<div class="ex-row"><span class="{rcls}">{_e(label)}</span><div class="{ccls}">{body}</div></div>'


def _excerpt(trace: CanonicalTrace, *, open_: bool = False) -> str:
    rows: list[str] = []
    events = list(trace.effective_tool_events(redacted=True))
    by_call = {e.tool_call_id: e for e in events if e.tool_call_id}
    shown: set[int] = set()

    def result_row(ev: Any, fallback: str = "") -> str:
        body = ev.error_message or ev.result_text or (
            json.dumps(ev.result, default=str) if ev.result is not None else fallback
        )
        return _row("error" if ev.is_error else "result", "tool", _rich(body, 400), code=True, err=ev.is_error)

    for m in trace.effective_messages(redacted=True):
        if m.role == "system":
            continue
        if m.role == "tool":
            ev = by_call.get(m.tool_call_id or "")
            if ev is not None and id(ev) in shown:
                continue
            if ev is not None:
                shown.add(id(ev))
                rows.append(result_row(ev, m.content))
            else:
                rows.append(_row("result", "tool", _rich(m.content, 400), code=True))
            continue
        label = {"user": "User", "assistant": "Assistant"}.get(m.role, m.role)
        if m.content:
            rows.append(_row(label, m.role, _rich(m.content)))
        elif m.role == "assistant" and not m.tool_calls:
            rows.append(_row(label, m.role, '<span class="faint">Empty response</span>'))
        for tc in m.tool_calls:
            rows.append(_row("call", "tool", f"<b>{_e(tc.name)}</b>({_args_inline(tc.arguments)})", code=True))
            ev = by_call.get(tc.id)
            if ev is None or id(ev) in shown:
                ev = next(
                    (e for e in events if id(e) not in shown and e.name == tc.name and e.step_index >= m.step_index),
                    None,
                )
            if ev is not None:
                shown.add(id(ev))
                rows.append(result_row(ev))
    for ev in events:
        if id(ev) not in shown:
            body = ev.error_message or ev.result_text or ""
            rows.append(_row(ev.name, "tool", _rich(body, 400), code=True, err=ev.is_error))

    m = trace.metrics
    tokens = m.total_tokens or (m.input_tokens + m.output_tokens)
    meta = [
        f'<span class="ex-id">{_e(trace.trace_id)}</span>',
        f"{m.total_latency_ms / 1000:.2f}s" if m.total_latency_ms else "",
        f"{tokens:,} tok" if tokens else "",
        _e(m.model) if m.model else "",
        f'<span class="pii-n">{trace.pii_redacted_count} PII redacted</span>' if trace.pii_redacted_count else "",
    ]
    sep = '<span class="sep">·</span>'
    if trace.capabilities.can_replay_step:
        cap = '<span class="cap" title="Has step data: autoeval replay --step can re-run it">replayable</span>'
        cmd = f"autoeval replay --step --trace {trace.trace_id}"
        why = "Re-run this trace's next step under a new prompt or model"
    else:
        cap = '<span class="cap eval" title="No replayable step data: usable for evals, not step replay">eval-only</span>'
        cmd, why = "autoeval calibrate", "No step data to replay. Label it against the judge instead"
    foot = (
        f'<div class="ex-foot"><span class="ex-foot-k">{_e(why)}</span>'
        f'<code class="cmd" data-copy="{_e(cmd)}" title="Click to copy">{_e(cmd)}</code>'
        f'<button class="copy" type="button" data-copy="{_e(cmd)}" '
        f'aria-label="Copy command: {_e(cmd)}" title="Copy command">{_icon("copy")}</button></div>'
    )
    empty = '<div class="faint">Empty trace.</div>'
    return (
        f'<details class="excerpt"{" open" if open_ else ""}><summary>{_icon("chev", "chev")}'
        f'<span class="ex-meta">{sep.join(x for x in meta if x)}</span>{cap}</summary>'
        f'<div class="ex-body">{"".join(rows) or empty}</div>{foot}</details>'
    )


# ---------------------------------------------------------------------------
# Master list + detail inspector
# ---------------------------------------------------------------------------


def _scale_max(modes: list[FailureMode], n_traces: int) -> float:
    """Upper bound of the density-bar axis, in percent of traces.

    Never smaller than 25% so a mode hitting 8% of traces reads as 8%-ish,
    not as a full bar; grows with the largest mode so nothing clips.
    """
    top = max((_pct(len(set(m.trace_ids)), n_traces) for m in modes), default=0.0)
    return min(100.0, max(25.0, top * 1.25))


def _master_row(mode: FailureMode, idx: int, dom: str, n_traces: int, scale: float) -> str:
    n = len(set(mode.trace_ids))
    share = _pct(n, n_traces)
    width = min(100.0, 100.0 * share / scale) if scale else 0.0
    sev = _sev(mode)
    prov_label, prov_tip = _prov(mode)
    sel = idx == 0
    return f"""
      <button class="mrow" type="button" role="tab" id="tab-{dom}" aria-controls="pane-{dom}"
        aria-selected="{"true" if sel else "false"}" tabindex="{0 if sel else -1}" data-mode="{_e(mode.mode_id)}">
        <span class="dot {sev}" title="{_SEV_LABEL[sev]} severity"></span>
        <span class="mrow-main">
          <span class="mrow-title">{_e(mode.name)}</span>
          <span class="mrow-meta">
            <span class="dbar" title="{share:.1f}% of traces (bar axis 0–{scale:.0f}%)"><i class="{sev}" style="width:{width:.1f}%"></i></span>
            <span class="mrow-n"><b>{n}</b> / {n_traces} ({share:.0f}%)</span>
            <span class="ptag" title="{_e(prov_tip)}">{_e(prov_label)}</span>
          </span>
        </span>
      </button>"""


def _evidence(mode: FailureMode) -> str:
    quotes = [q for q in mode.sample_quotes[:_MAX_QUOTES] if q]
    if not quotes:
        return ""
    first = f'<p class="ev-q">{_rich(quotes[0], 320)}</p>'
    rest = ""
    if len(quotes) > 1:
        more = len(quotes) - 1
        rest = (
            f'<details class="ev-more"><summary>{_icon("chev", "chev")}+{more} more snippet{"s" if more > 1 else ""}</summary>'
            + "".join(f'<p class="ev-q">{_rich(q, 320)}</p>' for q in quotes[1:])
            + "</details>"
        )
    return f'<section class="d-sec"><h2>Evidence</h2><div class="evidence">{first}{rest}</div></section>'


def _questions(mode: FailureMode) -> str:
    if not mode.clarifying_questions:
        return ""
    items = []
    for q in mode.clarifying_questions[:5]:
        ans = mode.clarifying_answers.get(q)
        items.append(f"<li>{_e(q)}" + (f'<span class="ans">{_e(ans)}</span>' if ans else "") + "</li>")
    n = min(len(mode.clarifying_questions), 5)
    return (
        f'<details class="qs-d"><summary>{_icon("chev", "chev")}Clarifying questions '
        f'<span class="cnt">({n})</span></summary><ul class="qs">{"".join(items)}</ul></details>'
    )


def _cmd_btn(cmd: str) -> str:
    return (
        f'<button class="cmd-btn" type="button" data-copy="{_e(cmd)}" title="Copy command" '
        f'aria-label="Copy command: {_e(cmd)}"><code>{_e(cmd)}</code>{_icon("copy", "cb-i")}</button>'
    )


def _flow(steps: tuple[str, ...] = ("autoeval generate --yes", "autoeval calibrate", "autoeval replay --step")) -> str:
    arrow = _icon("arrow", "flow-arrow")
    chain = arrow.join(_cmd_btn(s) for s in steps)
    return f'<footer class="flow"><div class="flow-row"><span class="flow-k">Next</span>{chain}</div></footer>'


def _detail(
    mode: FailureMode, idx: int, dom: str, n_traces: int, traces_by_id: dict[str, CanonicalTrace]
) -> str:
    affected = sorted(set(mode.trace_ids))
    share = _pct(len(affected), n_traces)
    sev = _sev(mode)
    prov_label, prov_tip = _prov(mode)
    status = (
        f'<span class="status s-{_e(mode.status)}">{_e(mode.status)}</span>' if mode.status != "pending" else ""
    )

    picked = [traces_by_id[t] for t in affected if t in traces_by_id][:_MAX_EMBED]
    excerpt_block = ""
    if picked:
        first = "".join(_excerpt(t, open_=i == 0) for i, t in enumerate(picked[:_MAX_EXCERPTS]))
        rest = picked[_MAX_EXCERPTS:]
        more_block = ""
        if rest:
            more_block = (
                f'<details class="more-tr"><summary>{_icon("chev", "chev")}'
                f"Show {_plural(len(rest), 'more trace')}</summary>"
                f'<div class="excerpts">{"".join(_excerpt(t) for t in rest)}</div></details>'
            )
        count = str(len(affected)) if len(picked) == len(affected) else f"{len(picked)} of {len(affected)}"
        excerpt_block = (
            f'<section class="d-sec"><h2>Redacted trace excerpts <span class="h-n">{count}</span></h2>'
            f'<div class="excerpts">{first}</div>{more_block}</section>'
        )

    return f"""
    <section class="pane" role="tabpanel" id="pane-{dom}" aria-labelledby="tab-{dom}"{"" if idx == 0 else " hidden"}>
      <header class="d-head">
        <div class="badges">
          <span class="sev {sev}"><i></i>{_SEV_LABEL[sev]} severity</span>
          <span class="ptag" title="{_e(prov_tip)}">{_e(prov_label)}</span>{status}
        </div>
        <h1>{_e(mode.name)}</h1>
        <div class="d-count"><b>{len(affected)}</b> of {_plural(n_traces, "trace")} · {share:.0f}%</div>
        <p class="desc">{_e(mode.description)}</p>
      </header>
      {_evidence(mode)}
      {excerpt_block}
      {_questions(mode)}
      {_flow()}
    </section>"""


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
    pii_total = sum(t.pii_redacted_count for t in traces)
    modes = _rank_modes(summary.failure_modes)

    pills = '<span class="msep" aria-hidden="true">·</span>'.join(
        [
            f'<span class="pill"><b>{n_traces:,}</b> traces</span>',
            (
                f'<span class="pill" title="Traces with step data that `autoeval replay --step` can re-run">'
                f"<b>{replay_ready}/{n_loaded}</b> replayable</span>"
            ),
            (
                f'<span class="pill" title="PII values replaced locally before anything was sent to an LLM">'
                f"<b>{pii_total:,}</b> PII redacted</span>"
            ),
            f'<span class="pill" title="LLM spend for this scan"><b>{_usd(summary.llm_cost_usd)}</b></span>',
        ]
    )

    if modes:
        scale = _scale_max(modes, n_traces)
        doms = [_dom_id(m, i) for i, m in enumerate(modes)]
        rows = "".join(_master_row(m, i, doms[i], n_traces, scale) for i, m in enumerate(modes))
        panes = "".join(_detail(m, i, doms[i], n_traces, traces_by_id) for i, m in enumerate(modes))
        counts = {s: sum(1 for m in modes if _sev(m) == s) for s in _SEV_RANK}
        sev_line = " · ".join(f"{counts[s]} {s}" for s in _SEV_RANK if counts[s])
        master = f"""
    <div class="m-head">
      <h2>Failure modes <span class="h-n">{len(modes)}</span></h2>
      <span class="m-sev">{_e(sev_line)}</span>
    </div>
    <div class="m-list" role="tablist" aria-orientation="vertical" aria-label="Failure modes">{rows}
    </div>
    <div class="m-foot">
      <span>Bars show share of {_plural(n_traces, "trace")}, axis 0–{scale:.0f}%</span>
      <span class="keys"><kbd>J</kbd><kbd>K</kbd> to move</span>
    </div>"""
        detail = panes
    else:
        master = """
    <div class="m-head"><h2>Failure modes <span class="h-n">0</span></h2></div>
    <div class="m-empty">Nothing clustered into a failure mode.</div>"""
        detail = f"""
    <section class="pane empty-pane">
      {_icon("inbox", "empty-i")}
      <h1>No failure modes found</h1>
      <p class="desc">The scan ran over {_plural(n_traces, "trace")} and found no recurring failures.
        Import more production traces, or scan again with an LLM harness for deeper discovery.</p>
      {_flow(("autoeval import", "autoeval scan"))}
    </section>"""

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
<header class="top">
  <div class="brand">{_MARK}<span>autoeval</span><span class="crumb-sep">/</span><span class="crumb">Scan</span></div>
  <div class="pills">{pills}</div>
  <div class="top-right">
    <span class="when" title="Scan {_e(summary.scan_id)} · harness {_e(summary.harness_used)}">{_e(_fmt_dt(summary.created_at))}</span>
    <button class="icon-btn" id="theme" type="button" aria-label="Toggle theme" title="Toggle theme (T)">{_icon("sun", "ic-sun")}{_icon("moon", "ic-moon")}</button>
  </div>
</header>
<div class="wb">
  <aside class="master">{master}
  </aside>
  <main class="detail" id="detail">{detail}
  </main>
</div>
<script>{_BODY_JS}</script>
</body>
</html>
"""
    output_path.write_text(doc, encoding="utf-8")
    return output_path


# ---------------------------------------------------------------------------
# Theme tokens, CSS and JS (palette shared with calibrate.html)
# ---------------------------------------------------------------------------

_LIGHT = {
    "background": "#fcfcfc",
    "card": "#ffffff",
    "muted": "#fafafa",
    "foreground": "#27272a",
    "muted-foreground": "#71717b",
    "text-2": "#52525b",
    "border": "#e4e4e7",
    "border-strong": "#d4d4d8",
    "primary": "#1b4ed8",
    "primary-foreground": "#ffffff",
    "hover": "#f4f4f5",
    "success-text": "#047857",
    "success-surface": "rgba(16,185,129,0.10)",
    "destructive-text": "#b91c1c",
    "destructive-surface": "rgba(251,44,54,0.07)",
    "pii-text": "#92400e",
    "pii-surface": "rgba(217,119,6,0.10)",
    "sev-high": "#e11d48",
    "sev-high-text": "#be123c",
    "sev-medium": "#d97706",
    "sev-medium-text": "#b45309",
    "sev-low": "#a1a1aa",
    "sev-low-text": "#52525b",
    "code-background": "#f4f4f5",
}
_DARK = {
    "background": "#000000",
    "card": "#111111",
    "muted": "#0a0a0a",
    "foreground": "#f5f5f5",
    "muted-foreground": "#818181",
    "text-2": "#a1a1aa",
    "border": "#1e1e21",
    "border-strong": "#2e2e33",
    "primary": "#346bf1",
    "primary-foreground": "#ffffff",
    "hover": "#18181b",
    "success-text": "#34d399",
    "success-surface": "rgba(16,185,129,0.12)",
    "destructive-text": "#fca5a5",
    "destructive-surface": "rgba(251,65,74,0.12)",
    "pii-text": "#fcd34d",
    "pii-surface": "rgba(254,154,0,0.12)",
    "sev-high": "#fb7185",
    "sev-high-text": "#fda4af",
    "sev-medium": "#f59e0b",
    "sev-medium-text": "#fcd34d",
    "sev-low": "#71717a",
    "sev-low-text": "#a1a1aa",
    "code-background": "#111111",
}


def _tokens(values: dict[str, str], scheme: str) -> str:
    return "".join(f"--{k}:{v};" for k, v in values.items()) + f"color-scheme:{scheme};"


_HEAD_JS = r"""
(function(){
  var t=new URLSearchParams(location.search).get("theme");
  if(t!=="light"&&t!=="dark"){try{t=localStorage.getItem("autoeval.report.theme");}catch(e){t=null;}}
  if(t!=="light"&&t!=="dark"){t=window.matchMedia&&matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";}
  document.documentElement.setAttribute("data-theme",t);
})();
"""

_BODY_JS = r"""
(function(){
  var root=document.documentElement, key="autoeval.report.theme";
  var tbtn=document.getElementById("theme");
  tbtn.onclick=function(){
    var next=root.getAttribute("data-theme")==="dark"?"light":"dark";
    root.setAttribute("data-theme",next);
    try{localStorage.setItem(key,next);}catch(e){}
  };
  document.addEventListener("click",function(e){
    var b=e.target.closest&&e.target.closest("[data-copy]");
    if(!b)return;
    e.preventDefault();e.stopPropagation();
    var txt=b.getAttribute("data-copy"), tip=b.title;
    function done(){
      b.classList.add("ok");b.title="Copied";
      clearTimeout(b._t);b._t=setTimeout(function(){b.classList.remove("ok");b.title=tip;},1400);
    }
    function legacy(){
      var ta=document.createElement("textarea");ta.value=txt;ta.setAttribute("readonly","");
      ta.style.position="fixed";ta.style.opacity="0";document.body.appendChild(ta);ta.select();
      try{if(document.execCommand("copy"))done();}catch(err){}
      ta.remove();
    }
    try{navigator.clipboard.writeText(txt).then(done,legacy);}catch(err){legacy();}
  });
  var rows=[].slice.call(document.querySelectorAll(".mrow"));
  var detail=document.getElementById("detail");
  function cur(){for(var i=0;i<rows.length;i++){if(rows[i].getAttribute("aria-selected")==="true")return i;}return 0;}
  function select(i,focus){
    if(!rows.length)return;
    i=Math.max(0,Math.min(rows.length-1,i));
    rows.forEach(function(r,j){
      var on=j===i;
      r.setAttribute("aria-selected",on?"true":"false");
      r.tabIndex=on?0:-1;
      var p=document.getElementById(r.getAttribute("aria-controls"));
      if(p)p.hidden=!on;
    });
    if(focus)rows[i].focus({preventScroll:true});
    rows[i].scrollIntoView({block:"nearest"});
    if(detail)detail.scrollTop=0;
    try{history.replaceState(null,"","#"+encodeURIComponent(rows[i].getAttribute("data-mode")));}catch(e){}
  }
  rows.forEach(function(r,i){r.onclick=function(){
    select(i,false);
    if(window.matchMedia&&matchMedia("(max-width: 900px)").matches){
      var p=document.getElementById(r.getAttribute("aria-controls"));
      if(p)p.scrollIntoView({block:"start"});
    }
  };});
  document.addEventListener("keydown",function(e){
    if(e.metaKey||e.ctrlKey||e.altKey)return;
    var tag=(e.target.tagName||"").toLowerCase();
    if(tag==="input"||tag==="textarea")return;
    var k=e.key, inDetail=!!(e.target.closest&&e.target.closest(".detail"));
    if(k==="j"||k==="J"||(k==="ArrowDown"&&!inDetail)){e.preventDefault();select(cur()+1,true);}
    else if(k==="k"||k==="K"||(k==="ArrowUp"&&!inDetail)){e.preventDefault();select(cur()-1,true);}
    else if(k==="t"||k==="T"){tbtn.click();}
  });
  var h=location.hash.slice(1);
  try{h=decodeURIComponent(h);}catch(e){}
  if(h){for(var i=0;i<rows.length;i++){if(rows[i].getAttribute("data-mode")===h){select(i,false);break;}}}
})();
"""

_CSS = (
    ":root,:root[data-theme=light]{" + _tokens(_LIGHT, "light") + "}"
    "@media (prefers-color-scheme:dark){:root:not([data-theme=light]){" + _tokens(_DARK, "dark") + "}}"
    ":root[data-theme=dark]{" + _tokens(_DARK, "dark") + "}"
    + r"""
:root{
  --radius:8px;
  --font-sans:ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI Variable Text","Segoe UI",system-ui,sans-serif;
  --font-mono:ui-monospace,"Cascadia Code","JetBrains Mono","SFMono-Regular",Consolas,monospace;
}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{display:flex;flex-direction:column;height:100vh;overflow:hidden;background:var(--background);color:var(--foreground);font:14px/1.55 var(--font-sans);-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
::selection{background:color-mix(in srgb,var(--primary) 24%,transparent);color:var(--foreground)}
*{scrollbar-width:thin;scrollbar-color:var(--border-strong) transparent}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-thumb{background:var(--border-strong);border-radius:10px;border:3px solid transparent;background-clip:content-box}
:focus{outline:none}
:focus-visible{outline:2px solid var(--primary);outline-offset:2px;border-radius:4px}
button{font:inherit;color:inherit}
h1,h2,h3{margin:0;font-weight:600;letter-spacing:-0.01em}
p{margin:0}
code,.mono{font-family:var(--font-mono)}
.faint{color:var(--muted-foreground)}
.sep{color:var(--border-strong);padding:0 7px}
.i{width:16px;height:16px;flex:none;fill:none;stroke:currentColor;stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round}
kbd{display:inline-grid;place-items:center;min-width:20px;height:20px;padding:0 5px;font:500 12px/1 var(--font-mono);color:var(--muted-foreground);background:var(--background);border:1px solid var(--border-strong);border-radius:4px}

/* top bar */
.top{flex:none;height:48px;display:flex;align-items:center;gap:20px;padding:0 16px;border-bottom:1px solid var(--border);background:var(--background)}
.brand{display:flex;align-items:center;gap:8px;font-weight:600;white-space:nowrap}
.mark{width:20px;height:20px;display:block}
.crumb-sep{color:var(--border-strong);font-weight:400}
.crumb{color:var(--muted-foreground);font-weight:500}
.pills{display:flex;align-items:center;min-width:0;overflow:hidden;font:12.5px/1 var(--font-mono);color:var(--muted-foreground);white-space:nowrap}
.pill{display:inline-flex;align-items:baseline;gap:5px;white-space:nowrap;font-variant-numeric:tabular-nums}
.pill b{color:var(--foreground);font-weight:500}
.msep{color:var(--border-strong);padding:0 9px}
.top-right{margin-left:auto;display:flex;align-items:center;gap:10px;font-size:13px;color:var(--muted-foreground);white-space:nowrap}
.icon-btn{width:30px;height:30px;display:grid;place-items:center;border:0;border-radius:var(--radius);background:none;color:#52525b;opacity:1;cursor:pointer}
:root[data-theme=dark] .icon-btn{color:#a1a1aa}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]) .icon-btn{color:#a1a1aa}}
.icon-btn .i{stroke-width:1.8}
.icon-btn:hover,:root[data-theme=dark] .icon-btn:hover{background:var(--hover);color:var(--foreground)}
.ic-sun{display:none}
:root[data-theme=dark] .ic-sun{display:block}
:root[data-theme=dark] .ic-moon{display:none}

/* workbench */
.wb{flex:1;min-height:0;display:grid;grid-template-columns:380px minmax(0,1fr)}
.master{min-height:0;display:flex;flex-direction:column;background:var(--muted);border-right:1px solid var(--border)}
.m-head{display:flex;align-items:baseline;justify-content:space-between;gap:12px;padding:16px 16px 8px}
.m-head h2{font-size:13px;font-weight:600}
.h-n{font-weight:400;color:var(--muted-foreground);margin-left:4px;font-variant-numeric:tabular-nums}
.m-sev{font-size:12.5px;color:var(--muted-foreground);font-variant-numeric:tabular-nums}
.m-list{flex:1;min-height:0;overflow:auto;padding:0 8px 8px;display:flex;flex-direction:column;gap:2px}
.m-empty{padding:4px 16px;font-size:13px;color:var(--muted-foreground)}
.mrow{display:flex;align-items:flex-start;gap:10px;width:100%;padding:9px 10px 10px;text-align:left;border:0;border-radius:6px;background:none;cursor:pointer}
.mrow:hover{background:color-mix(in srgb,var(--hover) 60%,transparent)}
.mrow[aria-selected=true]{background:var(--hover)}
.dot{flex:none;width:8px;height:8px;border-radius:50%;margin-top:6px}
.dot.high,.dbar i.high{background:var(--sev-high)}
.dot.medium,.dbar i.medium{background:var(--sev-medium)}
.dot.low,.dbar i.low{background:var(--sev-low)}
.mrow-main{flex:1;min-width:0;display:flex;flex-direction:column;gap:6px}
.mrow-title{font-size:13.5px;font-weight:500;line-height:1.38;color:var(--foreground);overflow-wrap:anywhere;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.mrow-meta{display:flex;align-items:center;gap:8px;min-width:0}
.mrow-meta .ptag{height:18px;padding:0 5px;width:80px;justify-content:center}
.ptag{flex:none;display:inline-flex;align-items:center;height:20px;padding:0 6px;border:1px solid var(--border-strong);border-radius:4px;font:12px/1 var(--font-mono);color:var(--text-2);white-space:nowrap}
.dbar{flex:1;min-width:40px;height:4px;border-radius:2px;background:var(--border);overflow:hidden}
.dbar i{display:block;height:100%;border-radius:2px}
.mrow-n{flex:none;min-width:88px;text-align:right;font-size:12.5px;color:var(--text-2);font-variant-numeric:tabular-nums;white-space:nowrap}
.mrow-n b{color:var(--foreground);font-weight:600}
.m-foot{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:10px 16px;border-top:1px solid var(--border);font-size:12.5px;color:var(--muted-foreground)}
.keys{display:inline-flex;align-items:center;gap:3px;white-space:nowrap}
.keys kbd:last-of-type{margin-right:3px}

/* detail inspector */
.detail{min-height:0;overflow:auto;background:var(--background)}
.pane{max-width:900px;margin:0 auto;padding:28px 36px 40px}
.d-head{padding-bottom:20px;border-bottom:1px solid var(--border)}
.badges{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.sev,.status{display:inline-flex;align-items:center;gap:6px;height:22px;padding:0 8px;border-radius:4px;font-size:12.5px;font-weight:500;white-space:nowrap}
.sev i{width:6px;height:6px;border-radius:50%;background:currentColor}
.sev.high{color:var(--sev-high-text);background:color-mix(in srgb,var(--sev-high) 12%,transparent)}
.sev.medium{color:var(--sev-medium-text);background:color-mix(in srgb,var(--sev-medium) 12%,transparent)}
.sev.low{color:var(--sev-low-text);background:var(--hover)}
.badges .ptag{height:22px}
.status{color:var(--text-2);border:1px solid var(--border)}
.status.s-accepted{color:var(--success-text);background:var(--success-surface);border-color:transparent}
.d-head h1{margin-top:12px;font-size:22px;line-height:1.25;letter-spacing:-0.02em}
.d-count{margin-top:6px;font-size:13.5px;color:var(--text-2);font-variant-numeric:tabular-nums}
.d-count b{color:var(--foreground);font-weight:600}
.desc{margin-top:12px;max-width:94ch;text-wrap:pretty}
.d-sec{padding-top:22px}
.d-sec h2{font-size:13px;font-weight:600;margin-bottom:8px;display:flex;align-items:baseline}
.evidence{background:var(--code-background);border:1px solid var(--border);border-radius:var(--radius);font:12.5px/1.6 var(--font-mono);overflow:hidden}
.ev-q{padding:10px 14px;white-space:pre-wrap;word-break:break-word;color:var(--foreground)}
.ev-more{border-top:1px solid var(--border)}
.ev-more summary{list-style:none;cursor:pointer;display:flex;align-items:center;gap:6px;padding:7px 12px;font:500 12.5px var(--font-sans);color:var(--text-2)}
.ev-more summary::-webkit-details-marker{display:none}
.ev-more summary:hover{color:var(--foreground)}
.ev-more .ev-q{border-top:1px solid var(--border)}
.chev{color:var(--muted-foreground);transition:transform .14s}
details[open]>summary .chev{transform:rotate(90deg)}
.excerpts{display:flex;flex-direction:column;gap:6px}
.excerpt{border:1px solid var(--border);border-radius:var(--radius);background:var(--card)}
.excerpt summary{list-style:none;cursor:pointer;display:flex;align-items:center;gap:8px;padding:8px 12px;font-size:13px;color:var(--muted-foreground);font-variant-numeric:tabular-nums}
.excerpt summary::-webkit-details-marker{display:none}
.excerpt summary:hover{color:var(--text-2)}
.ex-meta{flex:1;min-width:0;display:flex;flex-wrap:wrap;align-items:baseline}
.ex-id{font-family:var(--font-mono);color:var(--foreground);font-weight:500}
.pii-n{color:var(--pii-text)}
.cap{flex:none;font:12px var(--font-mono);color:var(--text-2);background:var(--hover);border-radius:4px;padding:1px 7px}
.cap.eval{color:var(--sev-medium-text);background:color-mix(in srgb,var(--sev-medium) 10%,transparent)}
.ex-foot{display:flex;align-items:center;gap:8px;padding:6px 8px 6px 14px;border-top:1px solid var(--border);font-size:12.5px;color:var(--muted-foreground)}
.ex-foot-k{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ex-foot code{flex:none;font-size:12.5px;color:var(--foreground);background:var(--code-background);border:1px solid var(--border);border-radius:6px;padding:2px 8px;white-space:nowrap;cursor:pointer}
.ex-foot code:hover{border-color:var(--border-strong)}
[data-copy]{position:relative}
[data-copy].ok::after{content:"Copied";position:absolute;bottom:calc(100% + 6px);left:50%;transform:translateX(-50%);padding:3px 7px;border-radius:4px;background:var(--foreground);color:var(--background);font:500 11.5px/1.2 var(--font-sans);white-space:nowrap;pointer-events:none;z-index:6}
.copy{flex:none;width:26px;height:26px;display:grid;place-items:center;border:0;border-radius:6px;background:none;color:var(--muted-foreground);cursor:pointer}
.copy .i{width:14px;height:14px}
.copy:hover{background:var(--hover);color:var(--foreground)}
.copy.ok{color:var(--success-text)}
.ex-body{border-top:1px solid var(--border);padding:12px 14px 14px;display:flex;flex-direction:column;gap:8px;max-height:460px;overflow:auto}
.ex-row{display:grid;grid-template-columns:76px minmax(0,1fr);gap:12px;font-size:13px}
.ex-r{color:var(--muted-foreground);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;padding-top:1px}
.ex-r.r-user{color:var(--foreground);font-weight:500}
.ex-r.r-assistant{color:var(--foreground);font-weight:500}
.ex-r.err{color:var(--destructive-text)}
.ex-c{white-space:pre-wrap;word-break:break-word;max-width:72ch}
.ex-c.code{font:12.5px/1.55 var(--font-mono);color:var(--text-2);background:var(--hover);padding:4px 8px;border-radius:4px;max-width:none}
.ex-c.code b{color:var(--foreground);font-weight:600}
.ex-c.err{color:var(--destructive-text);background:var(--destructive-surface)}
.pii{font:500 12.5px var(--font-mono);color:var(--pii-text);background:var(--pii-surface);padding:0 4px;border-radius:3px;white-space:nowrap}
.more-tr{margin-top:6px}
.more-tr>summary{list-style:none;cursor:pointer;display:inline-flex;align-items:center;gap:6px;padding:5px 2px;font-size:13px;font-weight:500;color:var(--text-2)}
.more-tr>summary::-webkit-details-marker{display:none}
.more-tr>summary:hover{color:var(--foreground)}
.more-tr[open]>summary{margin-bottom:6px}
.qs-d{margin-top:22px;border-top:1px solid var(--border);padding-top:14px}
.qs-d summary{list-style:none;cursor:pointer;display:flex;align-items:center;gap:6px;font-size:13px;font-weight:600;color:var(--foreground)}
.qs-d summary::-webkit-details-marker{display:none}
.qs-d .cnt{font-weight:400;color:var(--muted-foreground)}
.qs{margin:10px 0 0;padding-left:40px;max-width:72ch}
.qs li{margin:4px 0}
.qs li::marker{color:var(--muted-foreground)}
.ans{display:block;color:var(--success-text);font-size:13px}
.flow{margin-top:26px;padding-top:14px;border-top:1px solid var(--border);display:flex;flex-direction:column;gap:8px}
.flow-row{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.flow-k{font-size:12.5px;font-weight:500;color:var(--muted-foreground);margin-right:2px}
.cmd-btn{display:inline-flex;align-items:center;gap:6px;padding:3px 6px 3px 8px;border:1px solid var(--border);border-radius:6px;background:var(--code-background);cursor:pointer;color:var(--foreground)}
.cmd-btn code{font-size:12.5px;white-space:nowrap}
.cmd-btn .cb-i{width:13px;height:13px;color:var(--muted-foreground)}
.cmd-btn:hover{border-color:var(--border-strong)}
.cmd-btn:hover .cb-i{color:var(--foreground)}
.cmd-btn.ok{border-color:color-mix(in srgb,var(--success-text) 45%,var(--border))}
.cmd-btn.ok .cb-i{color:var(--success-text)}
.flow-arrow{width:14px;height:14px;color:var(--muted-foreground)}
.empty-pane{text-align:left;padding-top:64px}
.empty-i{width:20px;height:20px;color:var(--muted-foreground)}
.empty-pane h1{font-size:18px;margin-top:10px}

@media (max-width:1100px){.pills>:nth-child(n+4){display:none}}
@media (max-width:900px){
  body{display:block;height:auto;overflow:auto}
  .top{position:sticky;top:0;z-index:5;gap:12px}
  .pane{scroll-margin-top:56px}
  .pills,.when{display:none}
  .wb{display:block}
  .master{border-right:0;border-bottom:1px solid var(--border)}
  .m-list{overflow:visible}
  .detail{overflow:visible}
  .pane{padding:22px 16px 32px}
  .m-foot .keys{display:none}
  .ex-foot-k{display:none}
}
@media (max-width:560px){
  .ex-row{grid-template-columns:1fr;gap:2px}
  .d-head h1{font-size:19px}
}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
@media print{
  body{display:block;height:auto;overflow:visible}
  .master,.icon-btn,.copy{display:none}
  .more-tr>.excerpts{display:flex}
  .wb{display:block}
  .detail{overflow:visible}
  .pane[hidden]{display:block}
  .pane{break-after:page}
  .excerpt{break-inside:avoid}
}
"""
)
