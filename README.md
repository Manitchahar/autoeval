# AutoEval

**Turn agent traces into regression tests. Let your coding agent run them on its own changes.**

A ticket router gets better at recognizing invoice requests. Its score goes up, but it now sends “Change my invoice address” to billing instead of account support. AutoEval compares every check on every case, so the new failure blocks the change.

![A change passes seven of eight tickets but introduces a new failure](assets/screenshots/ticket-regression.png)

## Try it locally

Use Python 3.11 or newer. From this checkout, in a virtual environment, run

```sh
python -m pip install -e .
python examples/agent_loop.py
```

The [eight-ticket example](examples/agent_loop.py) runs two Python candidates three times each, writes two standalone HTML reports to a fresh temporary directory and prints their paths. No keys or external services are needed.

```text
v1   regression   fixed 2   broke 1
v2   passed       fixed 2   broke 0
```

The example uses existing route labels. For a second demo with tool calls, run `python -m autoeval demo --root ./snack-demo` in a fresh directory. Its agent and judge are scripted. Open `snack-demo/.autoeval/reports/scan_latest.html` to inspect a failure.

![Scan report from the offline tool-calling demo](assets/screenshots/scan_report_demo.png)

## Evaluate your application

Start with a JSONL export. AutoEval accepts chat messages, tool calls and results, or simple prompt and response pairs. Use stable, unique trace IDs. For closed-answer tasks you can supply one or more accepted answers on every row.

```jsonl
{"trace_id":"t1","prompt":"Please send my receipt","response":"sales","metadata":{"expected_answers":["billing"]}}
{"trace_id":"t2","prompt":"Change my invoice address","response":"account","metadata":{"expected_answers":["account"]}}
```

Run these commands in the application directory. Use the same `--root` for every step when the eval workspace is elsewhere.

```sh
python -m autoeval discover --path traces.jsonl --json
python -m autoeval validate --json
python -m autoeval freeze
python -m autoeval baseline --save main --json
python -m autoeval evaluate --text-agent candidate:route --trials 3 --save patch --json
python -m autoeval compare main patch --html diff.html --json
```

`--text-agent candidate:route` imports your local `candidate.py` and calls `route(text)` with the last user message. Use trusted code with test adapters for side effects. The callable can return a string or a record. For file-based workflows, page through `autoeval inputs --offset 0 --limit 10 --json`, produce one output per selected ID and use `autoeval evaluate --target candidate.jsonl --save patch`. Keep candidate outputs out of the source store.

- Text records use `{"trace_id":"t1","response":"billing"}`. Tool workflows require full candidate `messages` with user turns, calls, results and the final assistant decision. Include measured `latency_ms` and `usage` when the corresponding checks apply.
- A comparison exits 1 for new failures, flaky results, missing evidence or unverified checks. Existing failures stay visible as `still_failing`. Use `autoeval explain patch case_001 --evidence --json` for a redacted excerpt of an incorrect reference answer.
- Saved names are exclusive. Use a new name for each iteration. Comparisons require identical suite fingerprints and the same set of case, trace and check IDs.
- `run --frozen --fail-under 0.95` checks recorded data. Use `evaluate` and `compare` to test new application behavior. Restore the original inputs in CI. The lock checks their content and the generated files. Keep the approved lock in a trusted revision.

## Python API

```python
from autoeval import AutoEval
from my_app import respond

ev = AutoEval("./eval-workspace")
ev.import_traces("traces.jsonl")   # paths are relative to the workspace
ev.discover()
for check in ev.validate():
    print(check["check_id"], check["status"], check["reason"])

baseline = ev.run()
candidate = ev.evaluate(lambda request: respond(request["messages"]), trials=3)
diff = baseline.compare(candidate)
print(diff.summary())
diff.assert_no_regressions()
```

The request contains the trace ID and redacted conversation through the last user turn. The candidate receives neither the final recorded answer nor the accepted labels. Reopen an existing workspace with `AutoEval(path)` and skip discovery when the suite already exists.

## Coding agents

[The repository skill](.agents/skills/autoeval/SKILL.md) describes the shell workflow. `python -m autoeval init-guide` also generates an application-specific `evals.md`. To use MCP, launch the stdio server in the workspace with the Python interpreter where AutoEval is installed.

```json
{"mcpServers":{"autoeval":{"command":"python","args":["-m","autoeval","mcp"]}}}
```

| Task | MCP tools |
| --- | --- |
| Prepare | `import_traces`, `discover`, `validate_suite` |
| Investigate | `scan_traces`, `list_failures`, `run_evals`, `replay_step` |
| Test a change | `baseline`, `candidate_inputs`, `evaluate_candidate`, `compare`, `explain_case` |

## What the results mean

Offline discovery looks for structural failures such as repeated calls, empty replies, invalid tool arguments and numeric bounds. A healthy text-only sample may yield only a nonempty-reply smoke test. Accepted answers use exact matching after case folding and whitespace normalization. Keep open-ended work separate from closed-answer suites.

Validation challenges checks with controlled mutations and clean examples. It measures the behavior of each check. A successful mutation test cannot establish whether a policy is correct or how often a real agent fails. Semantic checks need independent labels. The minimum calibration rule requires five held-out passes and five held-out failures with at least 80% accuracy in each class. Small samples carry substantial uncertainty.

Discovery uses no network by default. To add semantic discovery, configure a model in `.autoeval/config.yaml` and supply a positive `--budget` and a policy file. Cost estimates are approximate. [The detailed guide](docs/guide.md) covers Langfuse, agent harnesses, blind calibration and next-step replay. Replay scores one recorded decision without executing tools. Full application runs use your code.

The local SQLite store retains raw data. Keep `.autoeval/` and raw exports private. Regex redaction is best effort. Review generated checks, examples, labels and reports before sharing them. Remote model calls and configured agent harnesses can transmit content. Only run trusted workspaces with custom Python checks.

## Reproduce the tests

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests examples/agent_loop.py benchmarks
python benchmarks/field.py --cache .autoeval/datasets --count 164
```

[Benchmark design and results](benchmarks/README.md) explain which records were selected, which faults were introduced and what the test leaves open.

On Windows machines where Application Control blocks the native module in Hypothesis 6.173.2, the test suite also runs with `python -m pip install hypothesis==6.124.7`. This only affects development tests.

MIT License.
