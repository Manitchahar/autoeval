"""Rich Typer CLI for autoeval."""

from __future__ import annotations

import contextlib
import math
import os
import sys
import webbrowser
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from autoeval import suite_lock
from autoeval.agent_cli import emit, register
from autoeval.calibration.server import run_calibration_server
from autoeval.compact import replay_summary, run_summary, scan_summary
from autoeval.config import AutoEvalConfig, load_config, save_config
from autoeval.demo import generate_demo_workspace
from autoeval.evaluators.runner import run_evals
from autoeval.generator.checks import generate_checks_from_modes, load_checks, save_checks
from autoeval.generator.dataset import (
    build_regression_set,
    load_regression_set,
    save_regression_set,
)
from autoeval.generator.guide import generate_evals_guide
from autoeval.harnesses.adapters import build_harness, detect_available_harnesses
from autoeval.importers.jsonl import import_jsonl
from autoeval.importers.langfuse import (
    LangfuseClient,
    import_langfuse,
    write_scores_to_langfuse,
)
from autoeval.llm import DemoLLMClient, build_llm_client
from autoeval.mcp_server import run_mcp_server
from autoeval.redaction import RegexRedactor
from autoeval.replay.step_replay import run_step_replay
from autoeval.scanner.discovery import run_scan
from autoeval.store import AutoEvalStore

app = typer.Typer(
    name="autoeval",
    help="Local-first, observability-agnostic auto-eval engine.",
    no_args_is_help=True,
)
if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(OSError, ValueError):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
console = Console()
register(app)


def _resolve_root(root: Path | None) -> Path:
    return (root or Path.cwd()).resolve()


def _parse_days(last: str) -> int:
    s = last.strip().lower()
    if s.endswith("d") and s[:-1].isdigit():
        return int(s[:-1])
    if s.isdigit():
        return int(s)
    raise typer.BadParameter(f"Expected day window like '7d' or '14', got '{last}'")


def _build_redactor(cfg: AutoEvalConfig, disabled: bool = False) -> RegexRedactor | None:
    if disabled or not cfg.redaction.enabled:
        return None
    return RegexRedactor(custom_patterns=cfg.redaction.custom_patterns)


def _read_policy_text(policy: Path | None, cfg: AutoEvalConfig, root: Path) -> tuple[str, str | None]:
    candidate = policy or (Path(cfg.policy_path) if cfg.policy_path else None)
    if candidate:
        resolved = candidate if candidate.is_absolute() else (root / candidate)
        if resolved.exists():
            return resolved.read_text(encoding="utf-8"), str(candidate)
    return "", None


@app.command()
def init(
    harness: str | None = typer.Option(
        None, "--harness", help="Harness provider: claude, codex, agy, copilot, api, demo"
    ),
    policy: Path | None = typer.Option(None, "--policy", help="Default policy/prompt markdown file"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Accept detected defaults non-interactively"),
    root: Path | None = typer.Option(None, "--root", help="Workspace directory"),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Detect local coding-agent harnesses and initialize `.autoeval/config.yaml`."""
    base = _resolve_root(root)
    cfg = load_config(base)
    detected = detect_available_harnesses()

    table = Table(title="Detected Local Harnesses", show_header=True)
    table.add_column("#", style="cyan", width=3)
    table.add_column("Provider", style="bold")
    table.add_column("Binary / Mode")
    table.add_column("Status")

    for idx, item in enumerate(detected, start=1):
        avail = item.get("available", False)
        status = "[green]found[/green]" if avail else "[dim]not found[/dim]"
        table.add_row(str(idx), str(item["name"]), str(item.get("command") or item["name"]), status)
    if not as_json:
        console.print(table)

    chosen = harness
    if not chosen:
        first_avail = next((d["name"] for d in detected if d.get("available")), "demo")
        if yes or as_json:
            chosen = str(first_avail)
        else:
            default_idx = next(
                (i for i, d in enumerate(detected, start=1) if d["name"] == first_avail), 1
            )
            raw_choice = typer.prompt(
                "Choose harness for scan / generate / calibrate (number or name)",
                default=str(default_idx),
            ).strip()
            if raw_choice.isdigit() and 1 <= int(raw_choice) <= len(detected):
                chosen = str(detected[int(raw_choice) - 1]["name"])
            else:
                chosen = raw_choice.lower()

    if chosen not in {"claude", "codex", "agy", "copilot", "api", "demo"}:
        raise typer.BadParameter(f"Unsupported harness '{chosen}'")

    cfg.harness.provider = chosen  # type: ignore[assignment]
    if policy is not None:
        cfg.policy_path = str(policy)

    out_path = save_config(cfg, base)
    if as_json:
        return emit({"config": str(out_path), "provider": chosen})
    console.print(f"[green]✓[/green] Saved config → [bold]{out_path}[/bold] (harness: [cyan]{chosen}[/cyan])")


@app.command("import")
def import_cmd(
    source: str = typer.Option("jsonl", "--source", "-s", help="Trace source: jsonl or langfuse"),
    path: Path | None = typer.Option(None, "--path", "-p", help="Path to JSONL file (for --source jsonl)"),
    last: str = typer.Option("7d", "--last", help="Lookback window for Langfuse (e.g., 7d)"),
    quiet_minutes: int = typer.Option(
        15, "--quiet-minutes", help="Skip Langfuse traces active within the last N minutes"
    ),
    no_redact: bool = typer.Option(False, "--no-redact", help="Disable regex PII redaction"),
    root: Path | None = typer.Option(None, "--root", help="Workspace directory"),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Import traces from JSONL or Langfuse into local SQLite with PII redaction."""
    base = _resolve_root(root)
    cfg = load_config(base)
    store = AutoEvalStore(root=base)
    redactor = _build_redactor(cfg, disabled=no_redact)

    src = source.lower().strip()
    if src == "jsonl":
        if path is None:
            raise typer.BadParameter("--path is required when --source jsonl")
        resolved = path if path.is_absolute() else (base / path)
        if not resolved.exists():
            raise typer.BadParameter(f"JSONL file not found: {resolved}")
        report = import_jsonl(resolved, store, redactor=redactor, source_label="jsonl")
    elif src == "langfuse":
        pub = os.environ.get(cfg.langfuse.public_key_env, "")
        sec = os.environ.get(cfg.langfuse.secret_key_env, "")
        if not pub or not sec:
            raise typer.BadParameter(
                f"Set {cfg.langfuse.public_key_env} and {cfg.langfuse.secret_key_env} to import from Langfuse."
            )
        days = _parse_days(last)
        lf = LangfuseClient(host=cfg.langfuse.host, public_key=pub, secret_key=sec)
        report = import_langfuse(
            store, lf, days=days, quiet_minutes=quiet_minutes, redactor=redactor
        )
    else:
        raise typer.BadParameter(f"Unknown source '{source}'. Expected 'jsonl' or 'langfuse'.")

    if as_json:
        return emit(report.model_dump(mode="json"))
    console.print(
        f"[green]✓[/green] Imported [bold]{report.imported_count}[/bold] traces "
        f"({report.session_count} sessions) → [dim]{store.path}[/dim]"
    )
    if report.skipped_active_count:
        console.print(f"[dim]  Skipped {report.skipped_active_count} active traces (<{quiet_minutes}m quiet)[/dim]")
    console.print(f"[green]✓[/green] Redacted [bold]{report.pii_fields_redacted}[/bold] PII fields")
    console.print(
        f"[cyan]ℹ[/cyan] Capabilities: [bold]{report.replay_capable_count} / {report.imported_count}[/bold] "
        f"ready for next-step replay ({report.eval_only_count} eval-only)"
    )
    for w in report.warnings:
        console.print(f"[yellow]![/yellow] {w}")


@app.command()
def scan(
    policy: Path | None = typer.Option(None, "--policy", help="Path to policy or system prompt file"),
    budget: float = typer.Option(2.0, "--budget", help="Max USD budget for Pass 2 LLM discovery"),
    max_traces: int = typer.Option(100, "--max-traces", help="Max traces to include in Pass 2"),
    harness: str | None = typer.Option(None, "--harness", help="Override harness provider for scan"),
    demo: bool = typer.Option(False, "--demo", help="Use zero-key offline DemoLLMClient"),
    root: Path | None = typer.Option(None, "--root", help="Workspace directory"),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run $0 deterministic checks + failure discovery and write an HTML scan report."""
    base = _resolve_root(root)
    cfg = load_config(base)
    store = AutoEvalStore(root=base)
    if store.count_traces() == 0:
        console.print("[yellow]No traces in store yet. Run `autoeval import` or `autoeval demo` first.[/yellow]")
        raise typer.Exit(code=1)

    policy_text, _ = _read_policy_text(policy, cfg, base)
    provider = "demo" if demo else (harness or cfg.harness.provider)
    if not math.isfinite(budget) or budget < 0:
        raise typer.BadParameter("Use a finite nonnegative budget.")
    if provider == "demo" and not demo and not store.is_demo():
        budget = 0  # Unconfigured projects get offline structural discovery.
    llm_client = build_llm_client(cfg.api, demo=demo or (provider == "demo" and store.is_demo()))
    active_harness = (
        build_harness(provider, llm_client=llm_client, timeout_seconds=cfg.harness.timeout_seconds)
        if budget > 0 and provider in {"claude", "codex", "agy", "copilot"}
        else None
    )

    summary = run_scan(
        store,
        policy_text=policy_text,
        budget_usd=budget,
        max_traces=max_traces,
        llm_client=llm_client,
        harness=active_harness,
        root=base,
    )

    if as_json:
        return emit(scan_summary(summary))
    table = Table(title=f"Discovered Failure Modes ({summary.traces_scanned} traces)", show_header=True)
    table.add_column("#", width=3, style="cyan")
    table.add_column("Source", width=13)
    table.add_column("Severity", width=8)
    table.add_column("Failure Mode", style="bold")
    table.add_column("Traces", justify="right")

    for idx, mode in enumerate(summary.failure_modes, start=1):
        src_badge = "[cyan]code[/cyan]" if mode.source == "deterministic" else f"[magenta]{mode.source}[/magenta]"
        sev_style = {"high": "red", "medium": "yellow", "low": "dim"}.get(mode.severity, "white")
        table.add_row(
            str(idx),
            src_badge,
            f"[{sev_style}]{mode.severity.upper()}[/{sev_style}]",
            mode.name,
            str(len(mode.trace_ids)),
        )
    console.print(table)
    if summary.report_path:
        console.print(f"[green]✓[/green] Static HTML report → [bold]{summary.report_path}[/bold]")


@app.command()
def generate(
    policy: Path | None = typer.Option(None, "--policy", help="Policy doc used to derive expected behavior"),
    max_cases: int = typer.Option(50, "--max-cases", help="Max regression set cases"),
    max_per_mode: int | None = typer.Option(
        None, "--max-per-mode", min=1, help="Max failure cases per failure mode (default: 20% of --max-cases)"
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Accept all modes non-interactively"),
    root: Path | None = typer.Option(None, "--root", help="Workspace directory"),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Review failure modes, answer clarifying questions, and write `checks.yaml` + `regression_set.json`."""
    base = _resolve_root(root)
    cfg = load_config(base)
    store = AutoEvalStore(root=base)
    if (base / suite_lock.LOCK_NAME).exists():
        raise typer.BadParameter("Generate a new version in a separate workspace. This suite is frozen.")
    latest = store.get_latest_scan()
    if not latest:
        console.print("[yellow]No scan found. Run `autoeval scan` first.[/yellow]")
        raise typer.Exit(code=1)

    modes = store.list_failure_modes(latest.scan_id)
    traces = store.list_traces()
    traces_by_id = {t.trace_id: t for t in traces}
    policy_text, policy_path_str = _read_policy_text(policy, cfg, base)

    if yes or as_json:
        for m in modes:
            m.status = "accepted"
            store.update_failure_mode(m, latest.scan_id)
    else:
        console.print("[bold]Review discovered failure modes:[/bold] [A]ccept  [R]ename  [D]rop")
        for idx, m in enumerate(modes, start=1):
            action = typer.prompt(
                f"  #{idx} [{m.source}] {m.name} ({len(m.trace_ids)} traces) — [A/R/D]",
                default="A",
            ).strip().upper()
            if action == "D":
                m.status = "dropped"
            else:
                if action == "R":
                    m.name = typer.prompt("    New name", default=m.name).strip()
                m.status = "accepted"
                if m.suggested_check_type == "llm_judge" and m.clarifying_questions:
                    for q_idx, q in enumerate(m.clarifying_questions[:3], start=1):
                        ans = typer.prompt(f"    Q{q_idx}: {q}", default="").strip()
                        if ans:
                            m.clarifying_answers[q] = ans
            store.update_failure_mode(m, latest.scan_id)

    checks_file = generate_checks_from_modes(
        modes, traces_by_id, policy_path=policy_path_str, policy_text=policy_text,
        inspected_trace_ids=set(latest.inspected_trace_ids),
    )
    checks_path = save_checks(checks_file, base / "checks.yaml")

    reg_set = build_regression_set(
        traces,
        modes,
        checks_file,
        policy_text=policy_text,
        policy_path=policy_path_str,
        max_cases=max_cases,
        max_per_mode=max_per_mode,
    )
    reg_path = save_regression_set(reg_set, base / "regression_set.json")

    if as_json:
        return emit({"checks": len(checks_file.checks), "cases": len(reg_set.cases)})
    code_n = sum(1 for c in checks_file.checks if c.type != "llm_judge")
    llm_n = sum(1 for c in checks_file.checks if c.type == "llm_judge")
    console.print(
        f"[green]✓[/green] Wrote [bold]{checks_path}[/bold] "
        f"({code_n} safe YAML checks + {llm_n} binary LLM judges)"
    )
    console.print(
        f"[green]✓[/green] Wrote [bold]{reg_path}[/bold] ({len(reg_set.cases)} balanced regression cases)"
    )


@app.command()
def calibrate(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host"),
    port: int = typer.Option(7777, "--port", help="Bind port"),
    demo: bool = typer.Option(False, "--demo", help="Use DemoLLMClient for judge & rubric calibration"),
    no_open: bool = typer.Option(False, "--no-open", help="Do not auto-open browser"),
    root: Path | None = typer.Option(None, "--root", help="Workspace directory"),
) -> None:
    """Launch the local Blind Human Calibration UI (`localhost:7777`)."""
    base = _resolve_root(root)
    url = f"http://{host}:{port}"
    console.print(
        Panel.fit(
            f"Blind Calibration UI running at [bold cyan]{url}[/bold cyan]\n"
            f"Shortcuts: [bold]P[/bold] Pass · [bold]F[/bold] Fail · [bold]S[/bold] Skip\n"
            f"Labels saved to [bold]{base / 'labels.jsonl'}[/bold]",
            title="autoeval calibrate",
        )
    )
    if not no_open:
        with contextlib.suppress(webbrowser.Error):
            webbrowser.open(url)
    run_calibration_server(base, host=host, port=port, demo=demo)


@app.command()
def freeze(
    root: Path | None = typer.Option(None, "--root", help="Workspace directory"),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Hash `checks.yaml` + `regression_set.json` into `suite.lock` for `run --frozen`."""
    base = _resolve_root(root)
    warnings = suite_lock.suite_warnings(base)
    for warning in ([] if as_json else warnings):
        console.print(f"  [yellow]ℹ {warning}[/yellow]")
    try:
        lock = suite_lock.write_lock(base)
    except (FileNotFoundError, ValueError) as exc:
        emit({"status": "error", "error": str(exc)}) if as_json else console.print(str(exc), markup=False)
        raise typer.Exit(code=1) from exc
    if as_json:
        return emit({"lock": lock, "warnings": warnings})
    console.print(
        f"[green]✓[/green] Froze {', '.join(lock['files'])} into [bold]{base / suite_lock.LOCK_NAME}[/bold]"
    )


@app.command()
def run(
    prod_sample: int = typer.Option(50, "--prod-sample", help="Random sample size for Prod Pass Rate"),
    write_back: bool = typer.Option(False, "--write-back", help="Write idempotent scores back to Langfuse"),
    fail_under: float | None = typer.Option(
        None, "--fail-under", help="Exit with code 1 if regression pass rate falls below this (0.0-1.0)"
    ),
    frozen: bool = typer.Option(
        False, "--frozen", help="Exit with code 1 unless the suite matches `suite.lock` (see `autoeval freeze`)"
    ),
    demo: bool = typer.Option(False, "--demo", help="Use DemoLLMClient"),
    root: Path | None = typer.Option(None, "--root", help="Workspace directory"),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Evaluate Prod Random Sample and Curated Regression Set separately, with optional write-back."""
    base = _resolve_root(root)
    if fail_under is not None and not (math.isfinite(fail_under) and 0 <= fail_under <= 1):
        raise typer.BadParameter("--fail-under must be in [0, 1].")
    problems = []
    if frozen or (base / suite_lock.LOCK_NAME).exists():
        problems = suite_lock.verify_lock(base)
        if as_json and problems and frozen:
            emit({"status": "error", "problems": problems})
        for problem in ([] if as_json else problems):
            console.print(f"  [{'red' if frozen else 'yellow'}]{'✗' if frozen else 'ℹ'} {problem}[/]")
        if problems and frozen:
            raise typer.Exit(code=1)
    cfg = load_config(base)
    store = AutoEvalStore(root=base)
    checks_path = base / "checks.yaml"
    if not checks_path.exists():
        msg = "checks.yaml not found. Run autoeval generate first."
        emit({"status": "error", "error": msg}) if as_json else console.print(msg)
        raise typer.Exit(code=1)

    checks_file = load_checks(checks_path)
    reg_path = base / "regression_set.json"
    reg_set = load_regression_set(reg_path) if reg_path.exists() else None
    if (frozen or fail_under is not None) and not (reg_set and reg_set.cases):
        msg = "A regression gate requires at least one regression case."
        emit({"status": "error", "error": msg}) if as_json else console.print(msg)
        raise typer.Exit(code=1)
    if fail_under is not None and problems:
        if as_json:
            emit({"status": "error", "problems": problems})
        raise typer.Exit(code=1)
    llm_client = build_llm_client(cfg.api, demo=demo or (cfg.harness.provider == "demo" and store.is_demo()))

    wb_fn = None
    if write_back:
        pub = os.environ.get(cfg.langfuse.public_key_env, "")
        sec = os.environ.get(cfg.langfuse.secret_key_env, "")
        if not pub or not sec:
            raise typer.BadParameter(
                f"Set {cfg.langfuse.public_key_env} and {cfg.langfuse.secret_key_env} for --write-back."
            )
        lf = LangfuseClient(host=cfg.langfuse.host, public_key=pub, secret_key=sec)
        wb_fn = lambda verdicts, traces_by_id: write_scores_to_langfuse(lf, verdicts, traces_by_id)

    try:
        summary = run_evals(
            store, checks_file, reg_set, llm_client,
            prod_sample_size=prod_sample, write_back_fn=wb_fn,
            regression_gate=fail_under is not None,
        )
    except ValueError as exc:
        emit({"status": "error", "error": str(exc)}) if as_json else console.print(str(exc), markup=False)
        raise typer.Exit(code=1) from exc

    failed = fail_under is not None and summary.regression_passed / summary.regression_n < fail_under
    if as_json:
        emit({**run_summary(summary), "warnings": problems, "threshold_failed": failed})
        if failed:
            raise typer.Exit(code=1)
        return
    if summary.prod_pass_rate:
        est = summary.prod_pass_rate
        label = "bias-corrected" if est.is_bias_corrected else "raw Wilson"
        half_ci = (est.ci_high - est.ci_low) / 2.0
        console.print(
            f"  [bold]Prod Pass Rate[/bold] (random n={summary.prod_sample_n}, {label}): "
            f"[cyan]{est.corrected_pass_rate * 100:.1f}% ± {half_ci * 100:.1f}%[/cyan] "
            f"[dim][{est.ci_low * 100:.1f}%, {est.ci_high * 100:.1f}%][/dim]"
        )
        if est.warning:
            console.print(f"  [yellow]ℹ {est.warning}[/yellow]")

    if summary.regression_n > 0:
        console.print(
            f"  [bold]Regression Set[/bold] (curated n={summary.regression_n}): "
            f"[bold]{summary.regression_passed}/{summary.regression_n}[/bold] "
            f"passed ({summary.regression_pass_rate * 100:.1f}%)"
        )

    if summary.written_back_count:
        console.print(
            f"  [green]✓[/green] Wrote [bold]{summary.written_back_count}[/bold] idempotent scores to Langfuse"
        )

    if failed:
        console.print(
            f"[red]✗ Regression pass rate {summary.regression_pass_rate:.1%} is below threshold {fail_under:.1%}[/red]"
        )
        raise typer.Exit(code=1)


@app.command()
def replay(
    step: bool = typer.Option(True, "--step/--no-step", help="Run next-step replay on captured history"),
    prompt: Path | None = typer.Option(None, "--prompt", help="Path to candidate system prompt file"),
    model: str | None = typer.Option(None, "--model", help="Candidate model override"),
    trace: str | None = typer.Option(None, "--trace", help="Replay only a single trace_id"),
    k: int = typer.Option(3, "--k", min=1, max=20, help="Number of trials per case"),
    allow_unlocked: bool = typer.Option(
        False,
        "--allow-unlocked",
        help="Allow replay even when suite.lock verification fails",
    ),
    demo: bool = typer.Option(False, "--demo", help="Use DemoLLMClient"),
    root: Path | None = typer.Option(None, "--root", help="Workspace directory"),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Replay step k with exact recorded history + tool outputs under a new prompt or model."""
    if not step:
        console.print("[yellow]Only next-step replay (`--step`) is supported in v0.1.[/yellow]")
        raise typer.Exit(code=1)

    base = _resolve_root(root)
    if not allow_unlocked and (base / suite_lock.LOCK_NAME).exists():
        problems = suite_lock.verify_lock(base)
        if problems:
            if as_json:
                emit({"status": "error", "problems": problems})
            else:
                for problem in problems:
                    console.print(f"  [red]✗ {problem}[/red]")
                console.print(
                    "[red]Suite lock verification failed. Pass --allow-unlocked to override.[/red]"
                )
            raise typer.Exit(code=1)
    cfg = load_config(base)
    store = AutoEvalStore(root=base)
    checks_file = load_checks(base / "checks.yaml")
    reg_set = load_regression_set(base / "regression_set.json")

    if trace:
        matched = [c for c in reg_set.cases if c.trace_id == trace]
        if not matched:
            found = store.get_trace(trace)
            if found is None:
                raise typer.BadParameter(f"Trace not found: {trace}")
            from autoeval.models import RegressionCase
            from autoeval.replay.step_replay import find_replay_step_index

            matched = [
                RegressionCase(
                    case_id=f"case-{found.trace_id}",
                    trace_id=found.trace_id,
                    bucket="failure",
                    replay_step_index=find_replay_step_index(found),
                )
            ]
        reg_set = reg_set.model_copy(update={"cases": matched})

    new_prompt_text: str | None = None
    prompt_source = "original"
    if prompt is not None:
        resolved = prompt if prompt.is_absolute() else (base / prompt)
        if not resolved.exists():
            raise typer.BadParameter(f"Prompt file not found: {resolved}")
        new_prompt_text = resolved.read_text(encoding="utf-8")
        prompt_source = str(prompt)

    llm_client = build_llm_client(cfg.api, demo=demo or (cfg.harness.provider == "demo" and store.is_demo()))
    try:
        summary = run_step_replay(
            store,
            reg_set,
            checks_file,
            llm_client,
            new_prompt=new_prompt_text,
            prompt_source=prompt_source,
            model=model,
            k_trials=k,
        )
    except ValueError as exc:
        emit({"status": "error", "error": str(exc)}) if as_json else console.print(str(exc), markup=False)
        raise typer.Exit(code=1) from exc

    if as_json:
        return emit(replay_summary(summary))
    delta = (summary.new_pass_rate - summary.baseline_pass_rate) * 100.0
    sign = "+" if delta >= 0 else ""
    case_word = "case" if summary.eligible_cases == 1 else "cases"
    skipped_note = (
        f" ([dim]{summary.skipped_missing_tools} skipped: missing tool_definitions[/dim])"
        if summary.skipped_missing_tools
        else ""
    )
    console.print(
        f"Replayed [bold]{summary.eligible_cases}[/bold] eligible {case_word}"
        f"{skipped_note}, k={summary.k_trials} trials"
    )
    base_traces = [
        t for t in (store.get_trace(d.trace_id) for d in summary.case_diffs) if t is not None
    ]
    base_lats = [t.metrics.total_latency_ms for t in base_traces if t.metrics.total_latency_ms]
    base_lat_str = f"{sum(base_lats) / len(base_lats):.0f} ms" if base_lats else "—"
    base_cost = sum(t.metrics.cost_usd for t in base_traces if t.metrics.cost_usd)
    base_cost_str = f"${base_cost:.4f}" if base_cost > 0 else "—"
    lat_delta_str = (
        f"{summary.avg_latency_ms - (sum(base_lats) / len(base_lats)):+.0f} ms"
        if base_lats and summary.avg_latency_ms
        else "—"
    )
    table = Table(show_header=True)
    table.add_column("Metric", style="bold")
    table.add_column("Baseline")
    table.add_column(f"Candidate ({prompt_source})")
    table.add_column("Delta")
    table.add_row(
        "Pass Rate",
        f"{summary.baseline_pass_rate * 100:.1f}%",
        f"{summary.new_pass_rate * 100:.1f}% ± {summary.new_pass_std * 100:.1f}%",
        f"[green]{sign}{delta:.1f}%[/green]" if delta >= 0 else f"[red]{sign}{delta:.1f}%[/red]",
    )
    if isinstance(llm_client, DemoLLMClient):
        # The offline demo client makes no network call, so its latency/cost are not real.
        table.add_row("Avg Latency", base_lat_str, "— (offline demo)", "n/a")
        table.add_row("Total Cost", base_cost_str, "$0.00 (offline)", "n/a")
    else:
        table.add_row("Avg Latency", base_lat_str, f"{summary.avg_latency_ms:.0f} ms", lat_delta_str)
        table.add_row("Total Cost", base_cost_str, f"${summary.total_cost_usd:.4f}", "—")
    console.print(table)
    console.print(
        f"  Diff:  [green]✓ Fixed: {summary.fixed_count}[/green]   "
        f"[red]✗ Broke: {summary.broke_count}[/red]   "
        f"[yellow]~ Flaky: {summary.flaky_count}[/yellow]"
    )


@app.command("init-guide")
def init_guide(
    root: Path | None = typer.Option(None, "--root", help="Workspace directory"),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Generate a tailored `evals.md` instruction file for Claude Code / Cursor / Codex."""
    base = _resolve_root(root)
    cfg = load_config(base)
    out = generate_evals_guide(base, cfg=cfg)
    if as_json:
        return emit({"guide": str(out)})
    console.print(f"[green]✓[/green] Generated coding-agent guide → [bold]{out}[/bold]")


@app.command()
def mcp() -> None:
    """Start the local stdio MCP server (`scan_traces`, `run_evals`, `replay_step`, `list_failures`)."""
    run_mcp_server()


@app.command()
def demo(
    count: int = typer.Option(60, "--count", help="Number of synthetic traces to generate"),
    root: Path | None = typer.Option(None, "--root", help="Workspace directory"),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """60-second zero-key demo: generate 60 SnackOverflow traces (6 planted bugs) and run full loop."""
    base = _resolve_root(root)
    if any((base / f).exists() for f in ("suite.lock", "checks.yaml", "regression_set.json", "policy.md", "snackoverflow_traces.jsonl",
                                             "prompt_v2.txt", "evals.md", ".autoeval/config.yaml")) or AutoEvalStore(root=base).count_traces():
        raise typer.BadParameter("Run the demo in an empty workspace using --root.")
    if as_json:
        with console.capture():
            _demo(base, count)
        store = AutoEvalStore(root=base)
        return emit({"scan": scan_summary(store.get_latest_scan()),
                     "run": run_summary(store.get_latest_eval_run()),
                     "replay": replay_summary(store.get_latest_replay_run())})
    _demo(base, count)


def _demo(base: Path, count: int):
    console.print(Panel.fit("Running zero-key SnackOverflow planted-bug demo", title="autoeval demo"))

    paths = generate_demo_workspace(base, count=count)
    cfg = load_config(base)
    cfg.harness.provider = "demo"
    cfg.policy_path = str(paths["policy_path"])
    save_config(cfg, base)

    store = AutoEvalStore(root=base)
    redactor = RegexRedactor()
    imp = import_jsonl(paths["jsonl_path"], store, redactor=redactor, source_label="demo")
    console.print(
        f"[green]✓[/green] Imported {imp.imported_count} demo traces "
        f"| Redacted {imp.pii_fields_redacted} PII fields "
        f"| {imp.replay_capable_count}/{imp.imported_count} replay-capable"
    )

    policy_text = paths["policy_path"].read_text(encoding="utf-8")
    llm = DemoLLMClient()
    scan_res = run_scan(store, policy_text=policy_text, llm_client=llm, root=base)
    console.print(
        f"[green]✓[/green] Scan discovered [bold]{len(scan_res.failure_modes)}[/bold] failure modes "
        f"→ [bold]{scan_res.report_path}[/bold]"
    )

    for m in scan_res.failure_modes:
        m.status = "accepted"
        store.update_failure_mode(m, scan_res.scan_id)

    traces = store.list_traces()
    checks_file = generate_checks_from_modes(
        scan_res.failure_modes, {t.trace_id: t for t in traces}, policy_path=str(paths["policy_path"]),
        policy_text=policy_text, inspected_trace_ids=set(scan_res.inspected_trace_ids),
    )
    save_checks(checks_file, base / "checks.yaml")

    reg_set = build_regression_set(
        traces,
        scan_res.failure_modes,
        checks_file,
        policy_text=policy_text,
        policy_path=str(paths["policy_path"]),
        max_cases=40,
    )
    save_regression_set(reg_set, base / "regression_set.json")

    eval_res = run_evals(store, checks_file, reg_set, llm, prod_sample_size=40)
    replay_res = run_step_replay(
        store,
        reg_set,
        checks_file,
        llm,
        new_prompt=paths["prompt_v2_path"].read_text(encoding="utf-8"),
        prompt_source=str(paths["prompt_v2_path"].name),
        k_trials=3,
    )
    guide_path = generate_evals_guide(base, cfg=cfg)

    console.print(
        f"[green]✓[/green] Baseline eval: Prod {eval_res.prod_pass_rate.raw_pass_rate * 100:.1f}% "
        f"| Regression {eval_res.regression_passed}/{eval_res.regression_n} "
        f"({eval_res.regression_pass_rate * 100:.1f}%)"
    )
    console.print(
        f"[green]✓[/green] Next-step replay (`prompt_v2.txt`, k=3): "
        f"{replay_res.baseline_pass_rate * 100:.1f}% → {replay_res.new_pass_rate * 100:.1f}% "
        f"([green]Fixed: {replay_res.fixed_count}[/green], "
        f"[red]Broke: {replay_res.broke_count}[/red], "
        f"[yellow]Flaky: {replay_res.flaky_count}[/yellow])"
    )
    console.print(f"[green]✓[/green] Guide → [bold]{guide_path}[/bold]")
    console.print("\nNext: run [bold cyan]autoeval calibrate --demo[/bold cyan] to open the Blind Calibration UI.")
