"""Public workspace API. Discovery is offline unless a semantic budget is requested."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path

from autoeval import suite_lock
from autoeval.comparison import Measurement, Observation, measurement_path
from autoeval.config import load_config
from autoeval.evaluators.runner import evaluate_trace, validate_suite
from autoeval.generator.checks import generate_checks_from_modes, load_checks, save_checks
from autoeval.generator.dataset import (
    build_regression_set,
    load_regression_set,
    save_regression_set,
)
from autoeval.importers.jsonl import import_jsonl, parse_trace_record
from autoeval.llm import DemoLLMClient, LLMClient, build_llm_client
from autoeval.models import (
    CanonicalTrace,
    ChecksFile,
    CheckSpec,
    ImportCapabilityReport,
    RegressionSet,
)
from autoeval.redaction import RedactionState, RegexRedactor
from autoeval.scanner.discovery import run_scan
from autoeval.store import AutoEvalStore


def _outputs(path: Path) -> dict[str, dict]:
    outputs = {}
    for index, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        key = row.get("trace_id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key or key in outputs:
            raise ValueError(f"Missing or duplicate trace_id on line {index}.")
        outputs[key] = row
    return outputs


def _request(trace: CanonicalTrace) -> dict:
    """Supply the conversation through the last user turn, never the reference answer."""
    messages = trace.effective_messages()
    end = max((i + 1 for i, m in enumerate(messages) if m.role == "user"), default=0)
    if not end:
        raise ValueError(f"No user input for trace {trace.trace_id}.")
    return {
        "trace_id": trace.trace_id,
        "messages": [m.model_dump(mode="json") for m in messages[:end]],
    }


class AutoEval:
    def __init__(
        self,
        root: str | Path = ".",
        *,
        llm_client: LLMClient | None = None,
        default_trials: int = 1,
    ):
        if not 1 <= default_trials <= 20:
            raise ValueError("Use 1 to 20 trials.")
        self.root = Path(root).resolve()
        self.cfg = load_config(self.root)
        self.store = AutoEvalStore(root=self.root)
        self.redactor = RegexRedactor(custom_patterns=self.cfg.redaction.custom_patterns)
        self._client = llm_client
        self.default_trials = default_trials

    def import_traces(self, path: str | Path) -> ImportCapabilityReport:
        return import_jsonl(self.root / path, self.store, redactor=self.redactor)

    def _judge(self) -> LLMClient:
        if self._client is not None:
            return self._client
        return build_llm_client(
            self.cfg.api, demo=self.cfg.harness.provider == "demo" and self.store.is_demo()
        )

    def discover(
        self,
        policy: str | Path | None = None,
        *,
        budget_usd: float = 0,
        max_cases: int = 50,
        replace: bool = False,
    ) -> AutoEval:
        """Generate a suite without prompts. Existing suites require explicit replacement."""
        if not math.isfinite(budget_usd) or budget_usd < 0 or max_cases < 1:
            raise ValueError("Use a finite nonnegative budget and a positive case count.")
        if (self.root / suite_lock.LOCK_NAME).exists():
            raise ValueError(
                "This suite is frozen. Generate a new version in a separate workspace."
            )
        if not replace and any((self.root / f).exists() for f in suite_lock.SUITE_FILES):
            raise FileExistsError(
                "Suite exists. Reuse it or explicitly replace the generated files."
            )
        traces = self.store.list_traces()
        if not traces:
            raise ValueError("Import traces before discovery.")
        path = policy or self.cfg.policy_path
        text = (self.root / path).read_text(encoding="utf-8-sig") if path else ""
        scan = run_scan(
            self.store,
            policy_text=text,
            budget_usd=budget_usd,
            root=self.root,
            llm_client=self._judge() if budget_usd else None,
        )
        by_id = {t.trace_id: t for t in traces}
        policy_path = str(path) if path else None
        checks = generate_checks_from_modes(
            scan.failure_modes,
            by_id,
            policy_path=policy_path,
            policy_text=text,
            inspected_trace_ids=set(scan.inspected_trace_ids or by_id),
        )
        if not checks.checks and all(
            t.messages and t.messages[-1].role == "assistant" and t.messages[-1].content.strip()
            for t in traces
        ):
            checks.checks.append(
                CheckSpec(
                    id="nonempty_answer",
                    name="Nonempty final reply",
                    type="regex",
                    params={"pattern": r"\S+", "scope": "final_assistant"},
                    description="Structural smoke test only. Cannot verify answer quality.",
                )
            )
        if not checks.checks:
            raise ValueError(
                "No checks discovered. Supply failing traces, a manual check or a semantic budget."
            )
        reg = build_regression_set(
            traces,
            scan.failure_modes,
            checks,
            policy_text=text,
            policy_path=policy_path,
            max_cases=max_cases,
        )
        validate_suite(checks, reg, by_id, require_cases=True)
        save_checks(checks, self.root / "checks.yaml")
        save_regression_set(reg, self.root / "regression_set.json")
        return self

    def _suite(self) -> tuple[ChecksFile, RegressionSet, dict[str, CanonicalTrace]]:
        checks, reg, traces, _ = self._load_suite()
        return checks, reg, traces

    def _load_suite(
        self,
    ) -> tuple[ChecksFile, RegressionSet, dict[str, CanonicalTrace], list[CanonicalTrace]]:
        """The suite, its own traces by ID, and every stored trace from the same read."""
        if (self.root / suite_lock.LOCK_NAME).exists():
            problems = suite_lock.verify_lock(self.root)
            if problems:
                raise ValueError(" ".join(problems))
        checks = load_checks(self.root / "checks.yaml")
        reg = load_regression_set(self.root / "regression_set.json")
        ids = {c.trace_id for c in reg.cases}
        stored = self.store.list_traces()
        traces = {t.trace_id: t for t in stored if t.trace_id in ids}
        validate_suite(checks, reg, traces, require_cases=True)
        return checks, reg, traces, stored

    def validate(self) -> list[dict]:
        from autoeval.validation import validate_checks

        checks, _, _, stored = self._load_suite()
        return validate_checks(checks, stored, self._client)

    def inputs(self, offset: int = 0, limit: int = 10) -> list[dict]:
        """Redacted requests, suitable for a local candidate runner."""
        _, reg, traces = self._suite()
        if offset < 0 or limit < 1:
            raise ValueError("Use a nonnegative offset and a positive limit.")
        return [_request(traces[c.trace_id]) for c in reg.cases[offset : offset + limit]]

    def load(self, name: str) -> Measurement:
        return Measurement.model_validate_json(measurement_path(self.root, name).read_bytes())

    def run(self, *, save: str | None = None) -> Measurement:
        """Measure the original regression cases on the same checks as evaluate()."""
        return self._measure(None, save, 1)

    def evaluate(
        self,
        agent: Callable[[dict], str | dict] | str | Path,
        *,
        save: str | None = None,
        trials: int | None = None,
    ) -> Measurement:
        """Measure a local callable or a JSONL file with one output per trace_id."""
        effective_trials = self.default_trials if trials is None else trials
        if not callable(agent):
            if effective_trials != 1:
                raise ValueError("Repeated trials require a callable.")
            agent = _outputs(self.root / agent)
        return self._measure(agent, save, effective_trials)

    def _measure(self, agent, save: str | None, trials: int) -> Measurement:
        if not 1 <= trials <= 20:
            raise ValueError("Use 1 to 20 trials.")
        if save is not None and measurement_path(self.root, save).exists():
            raise FileExistsError(f"Run {save!r} already exists. Choose a new name.")
        checks, reg, traces, stored = self._load_suite()
        if isinstance(agent, dict) and set(agent) != set(traces):
            raise ValueError(
                f"Candidate trace IDs differ: {len(traces.keys() - agent.keys())} missing, "
                f"{len(agent.keys() - traces.keys())} unexpected."
            )
        checks_by_id = {c.id: c for c in checks.checks}
        used_ids = {
            cid
            for case in reg.cases
            for cid in (case.applicable_check_ids or [c.id for c in checks.checks])
        }
        semantic = any(c.type == "llm_judge" and c.id in used_ids for c in checks.checks)
        client = self._judge() if semantic else None
        identity = {
            "files": suite_lock.suite_hashes(self.root),
            "inputs": suite_lock.trace_digest(traces),
        }
        if semantic:
            identity["judge"] = (
                type(client).__qualname__
                if self._client or isinstance(client, DemoLLMClient)
                else [self.cfg.api.base_url, self.cfg.api.model]
            )
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        from autoeval.validation import validate_checks

        evidence = validate_checks(checks, stored)
        unverified = [r["check_id"] for r in evidence if r["status"] != "validated"]
        rows = []
        details = {}
        for case in reg.cases:
            source = traces[case.trace_id]
            case_checks = (
                [checks_by_id[cid] for cid in case.applicable_check_ids]
                if case.applicable_check_ids
                else checks.checks
            )
            results = {c.id: [] for c in case_checks}
            missing_metrics = set()
            for _ in range(trials):
                trace = source
                if agent is not None:
                    output = agent(_request(source)) if callable(agent) else agent[case.trace_id]
                    trace = self._candidate(source, output)
                if source.tool_events and not trace.tool_events:
                    missing_metrics.update(
                        {
                            "no_tool_errors",
                            "arg_matches",
                            "arg_lte_tool_field",
                            "max_tool_retries",
                            "tool_not_called_after",
                            "tool_schema",
                            "claim_vs_outcome",
                            "edit_without_verify",
                            "near_duplicate_retry",
                            "tool_sequence",
                        }
                    )
                if trace.metrics.total_latency_ms <= 0:
                    missing_metrics.add("max_latency_ms")
                if not any(
                    (
                        trace.metrics.total_tokens,
                        trace.metrics.input_tokens,
                        trace.metrics.output_tokens,
                    )
                ):
                    missing_metrics.add("max_tokens")
                for v in evaluate_trace(trace, case_checks, client):
                    results[v.check_id].append(v)
                    if (
                        v.check_id == "reference_match"
                        and not v.passed
                        and case.case_id not in details
                    ):
                        details[case.case_id] = self._reference_evidence(source, trace)
            for check in case_checks:
                votes = results[check.id]
                abstained = next((v for v in votes if v.abstained), None)
                flaky = not abstained and len({v.passed for v in votes}) > 1
                example = next((v for v in votes if not v.passed), votes[0])
                reason = self.redactor.redact_text(example.reason, RedactionState())[:240]
                missing = check.type in missing_metrics or (
                    check.type == "json_schema"
                    and check.params.get("tool")
                    and "tool_schema" in missing_metrics
                )
                rows.append(
                    Observation(
                        case_id=case.case_id,
                        trace_id=case.trace_id,
                        check_id=check.id,
                        passed=None if flaky or missing or abstained else example.passed,
                        flaky=flaky,
                        trial_passes=[bool(v.passed) and not v.abstained for v in votes],
                        reason=(
                            "Missing measurement or tool evidence"
                            if missing
                            else (
                                "Judge abstained: "
                                + self.redactor.redact_text(abstained.reason, RedactionState())[:220]
                                if abstained and not flaky
                                else reason
                            )
                        ),
                        step_index=example.step_index,
                    )
                )
        result = Measurement(
            suite=digest,
            observations=rows,
            trials=trials,
            unverified_checks=unverified,
            evidence=details,
        )
        if save is not None:
            result.save(self.root, save)
        return result

    def _reference_evidence(self, source: CanonicalTrace, trace: CanonicalTrace) -> dict:
        state = RedactionState()

        def snippet(text: str) -> str:
            return self.redactor.redact_text(text, state)[:200]

        return {
            "input": snippet(
                next((m.content for m in reversed(source.messages) if m.role == "user"), "")
            ),
            "actual": snippet(trace.messages[-1].content if trace.messages else ""),
            "expected": [snippet(v) for v in source.metadata["expected_answers"][:5]],
        }

    def _candidate(self, source: CanonicalTrace, output: str | dict) -> CanonicalTrace:
        if isinstance(output, str):
            output = {"response": output}
        if (
            not isinstance(output, dict)
            or output.get("trace_id", source.trace_id) != source.trace_id
        ):
            raise ValueError("Expected text or a matching trace record from the candidate.")
        raw = dict(output, trace_id=source.trace_id)
        raw.pop("lineage", None)
        request = _request(source)
        if "messages" not in raw:
            if not isinstance(raw.get("response"), str):
                raise ValueError("Candidate must supply response text or a full messages array.")
            if source.tool_events or any(m.tool_calls for m in source.messages):
                raise ValueError(
                    "Tool traces require full candidate messages, including calls and results."
                )
            raw["messages"] = [
                *request["messages"],
                {"role": "assistant", "content": raw["response"]},
            ]
        trace = parse_trace_record(raw, 1, redactor=self.redactor)
        if not trace.messages or trace.messages[-1].role != "assistant":
            raise ValueError("Candidate has no final assistant decision.")
        user = [m.content for m in trace.effective_messages() if m.role == "user"]
        if user != [m["content"] for m in request["messages"] if m["role"] == "user"]:
            raise ValueError("Candidate changed the user inputs.")
        # Only the frozen source may supply a reference, never the candidate.
        return trace.model_copy(update={"metadata": source.metadata.copy()})
