"""Non-interactive commands shared with shell-based coding agents."""

from __future__ import annotations

import contextlib
import importlib
import json
import sys
from functools import wraps
from pathlib import Path

import httpx
import typer
import yaml
from pydantic import ValidationError

from autoeval import AutoEval


def emit(payload: object, compact: bool = True):
    typer.echo(
        json.dumps(payload, ensure_ascii=False, indent=None if compact else 2, allow_nan=False)
    )


def _action(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            payload = fn(*args, **kwargs)
        except (
            TypeError,
            ValueError,
            OSError,
            yaml.YAMLError,
            httpx.HTTPError,
            RuntimeError,
        ) as exc:
            # Schema errors and HTTP exceptions can contain raw inputs and credentials.
            message = str(exc) if isinstance(exc, (ValueError, OSError)) else type(exc).__name__
            if isinstance(exc, ValidationError):
                message = "Invalid fields: " + ", ".join(str(e["loc"]) for e in exc.errors()[:3])
            emit({"status": "error", "error": message[:500]})
            raise typer.Exit(2) from exc
        emit(payload, kwargs.get("as_json", False))
        if payload.get("status") in {"regression", "rejected", "inconclusive"}:
            raise typer.Exit(1)

    return wrapped


def validation_summary(ev: AutoEval) -> dict:
    checks = ev.validate()
    statuses = {r["status"] for r in checks}
    state = next((k for k in ("rejected", "inconclusive") if k in statuses), "validated")
    return {"status": state, "checks": checks}


def register(app: typer.Typer) -> None:
    @app.command()
    @_action
    def discover(
        path: Path | None = None,
        policy: Path | None = None,
        budget: float = 0.0,
        max_cases: int = 50,
        replace: bool = False,
        root: Path = Path("."),
        as_json: bool = typer.Option(False, "--json"),
    ):
        """Import optional traces, discover failures and challenge generated checks offline by default."""
        ev = AutoEval(root)
        if (ev.root / "suite.lock").exists() or (
            not replace
            and any((ev.root / name).exists() for name in ("checks.yaml", "regression_set.json"))
        ):
            raise ValueError(
                "Suite already exists. Use a fresh workspace or replace an unfrozen suite explicitly."
            )
        imported = ev.import_traces(path) if path else None
        if imported and not imported.imported_count and not imported.skipped_duplicate_count:
            raise ValueError("No valid records in the supplied file.")
        ev.discover(policy, budget_usd=budget, max_cases=max_cases, replace=replace)
        scan = ev.store.get_latest_scan()
        return {
            **validation_summary(ev),
            "traces": scan.traces_scanned,
            "report": scan.report_path,
            "warnings": imported.warnings if imported else [],
        }

    @app.command()
    @_action
    def validate(root: Path = Path("."), as_json: bool = typer.Option(False, "--json")):
        """Run mutation and clean-control tests. Unverified checks exit 1."""
        return validation_summary(AutoEval(root))

    @app.command()
    @_action
    def baseline(
        save: str = typer.Option(...),
        root: Path = Path("."),
        as_json: bool = typer.Option(False, "--json"),
    ):
        """Score and save the original cases once. A run name cannot be reused."""
        return AutoEval(root).run(save=save).summary()

    @app.command()
    @_action
    def inputs(
        offset: int = 0,
        limit: int = 10,
        root: Path = Path("."),
        as_json: bool = typer.Option(False, "--json"),
    ):
        """Page through redacted requests without the expected answers."""
        return {"inputs": AutoEval(root).inputs(offset, limit)}

    @app.command()
    @_action
    def evaluate(
        target: Path | None = typer.Option(None, help="Candidate JSONL keyed by trace_id"),
        text_agent: str | None = typer.Option(
            None, help="Run trusted local Python module:function on the final user text"
        ),
        trials: int = typer.Option(1, min=1, max=20),
        save: str = typer.Option(...),
        root: Path = Path("."),
        as_json: bool = typer.Option(False, "--json"),
    ):
        """Score candidate outputs against the original checks and trace IDs."""
        if (target is None) == (text_agent is None):
            raise ValueError("Choose one of --target or --text-agent.")
        ev = AutoEval(root)
        if target is not None:
            return ev.evaluate(target, save=save, trials=trials).summary()
        module, sep, name = text_agent.partition(":")
        if (
            not sep
            or not name.isidentifier()
            or not all(piece.isidentifier() for piece in module.split("."))
        ):
            raise ValueError("Use --text-agent module:function from the application directory.")
        sys.path.insert(0, str(Path.cwd()))
        with contextlib.redirect_stdout(sys.stderr):
            try:
                fn = getattr(importlib.import_module(module), name)
            except (ImportError, AttributeError) as exc:
                raise ValueError(
                    f"Could not load {text_agent}. Check the working directory and environment."
                ) from exc
            finally:
                sys.path.pop(0)
            if not callable(fn):
                raise TypeError(f"{text_agent} is not callable.")
            return ev.evaluate(
                lambda request: fn(request["messages"][-1]["content"]), save=save, trials=trials
            ).summary()

    @app.command()
    @_action
    def compare(
        baseline: str,
        candidate: str,
        html: Path | None = None,
        limit: int = typer.Option(5, min=0),
        root: Path = Path("."),
        as_json: bool = typer.Option(False, "--json"),
    ):
        """Compare per case and check. New failures or inconclusive results exit 1."""
        ev = AutoEval(root)
        before, after = ev.load(baseline), ev.load(candidate)
        report = before.compare(after)
        if html:
            from autoeval.comparison_report import render_comparison

            if html.suffix.lower() != ".html":
                raise ValueError("Use an .html filename for the comparison report.")
            render_comparison(ev.root / html, baseline, candidate, before, after, report)
        return report.summary(limit)

    @app.command()
    @_action
    def explain(
        run: str,
        case: str,
        evidence: bool = False,
        root: Path = Path("."),
        as_json: bool = typer.Option(False, "--json"),
    ):
        """Show individual check results for a case in a named measurement."""
        result = AutoEval(root).load(run)
        rows = [r.model_dump() for r in result.observations if r.case_id == case]
        if not rows:
            raise ValueError("Unknown case ID.")
        return {
            "observations": rows,
            **({"evidence": result.evidence.get(case)} if evidence else {}),
        }
