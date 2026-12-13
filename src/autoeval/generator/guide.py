"""Generate a repo-specific eval workflow for developers and coding agents."""

from __future__ import annotations

import os
from pathlib import Path

from autoeval.config import AutoEvalConfig, load_config

_IGNORED_DIRS = {"node_modules", "dist", "build", "venv", "vendor", "__pycache__", "coverage"}
_SOURCE_SUFFIXES = {".py", ".ts", ".tsx", ".js", ".mjs", ".cjs"}
_PROMPT_SUFFIXES = _SOURCE_SUFFIXES | {".md", ".txt", ".yaml", ".yml", ".jinja", ".jinja2"}

_PYTHON_CAPTURE = '''
```python
import json
from datetime import UTC, datetime
from pathlib import Path

def save_finished_trace(trace_id, messages, tools):
    path = Path(".autoeval/traces.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "trace_id": trace_id,
        "created_at": datetime.now(UTC).isoformat(),
        "messages": messages,
        "tools": tools,
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\\n")
```
'''

_NODE_CAPTURE = '''
```ts
import { appendFileSync, mkdirSync } from "node:fs";

function saveFinishedTrace(traceId: string, messages: unknown[], tools: unknown[]) {
  mkdirSync(".autoeval", { recursive: true });
  const record = {
    trace_id: traceId,
    created_at: new Date().toISOString(),
    messages,
    tools,
  };
  appendFileSync(".autoeval/traces.jsonl", JSON.stringify(record) + "\\n", "utf8");
}
```
'''


def generate_evals_guide(root: Path, cfg: AutoEvalConfig | None = None) -> Path:
    """Inspect repository conventions and write its runnable eval workflow."""
    root = root.resolve()
    config_file = root / ".autoeval" / "config.yaml"
    cfg = cfg or (load_config(root) if config_file.is_file() else AutoEvalConfig())
    has_python = has_node = langfuse = False
    prompts = []
    for directory, dirs, filenames in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in _IGNORED_DIRS)
        for filename in sorted(filenames):
            path = Path(directory, filename)
            relative = path.relative_to(root)
            name, suffix = filename.lower(), path.suffix.lower()
            has_python |= suffix == ".py" or name == "pyproject.toml"
            has_node |= suffix in _SOURCE_SUFFIXES - {".py"} or name == "package.json"
            if suffix in _PROMPT_SUFFIXES and (
                "prompt" in name or "prompts" in relative.parts[:-1]
            ):
                prompts.append(relative.as_posix())
            if name == "evals.md":
                continue
            if not langfuse and (
                suffix in _SOURCE_SUFFIXES
                or name in {"readme.md", "pyproject.toml", "requirements.txt", "package.json"}
            ):
                try:
                    with path.open(encoding="utf-8", errors="replace") as stream:
                        langfuse = "langfuse" in stream.read(120_000).lower()
                except OSError:
                    continue

    artifacts = {
        "checks.yaml": "check definitions and judge calibration",
        "labels.jsonl": "blind human verdicts",
        "regression_set.json": "recorded regression cases",
    }
    inventory = "\n".join(
        f"- `{name}` {'exists' if (root / name).is_file() else 'will be created'} ({purpose})."
        for name, purpose in artifacts.items()
    )
    prompt_paths = (
        "Prompt files found in this repo:\n\n" + "\n".join(f"- `{path}`" for path in prompts[:10])
        if prompts else "Find the system prompt at the agent's model-call site."
    )
    policy = (
        f"Use the configured policy at `{cfg.policy_path}` when reviewing failure modes."
        if cfg.policy_path else "Keep expected behavior in a versioned policy and configure its path at init."
    )
    capture = ""
    if has_python or not has_node:
        capture += _PYTHON_CAPTURE
    if has_node:
        capture += _NODE_CAPTURE
    langfuse_import = f'''
This repo mentions Langfuse. If the agent already exports its conversations there, reuse those
traces. Set `{cfg.langfuse.public_key_env}` and `{cfg.langfuse.secret_key_env}` in your shell, then run:

```sh
autoeval import --source langfuse
```

Record the exact `messages` and tool schemas as the generation input sent to Langfuse, and capture
the assistant response as its output. Check the import's replay-capable count before continuing.
Use the JSONL path below for agents without Langfuse or to verify instrumentation with one run.
''' if langfuse else ""
    setup = "```sh\nautoeval init\n```\n\n" if not config_file.is_file() else ""
    generate = "autoeval generate\n" if not (
        (root / "checks.yaml").is_file() and (root / "regression_set.json").is_file()
    ) else ""
    path = root / "evals.md"
    path.write_text(
        f'''# Evals for {root.name}

Run these commands from the repository root. Claude Code, Cursor, Codex, Antigravity (`agy`), and
Copilot can use this file as the workflow when changing the agent or its prompt.

{inventory}

## Connect traces

{setup}Scan and rubric authoring use the configured harness (`{cfg.harness.provider}`). Online judge and
replay calls use the configured model (`{cfg.api.model}`) and read credentials from
`{cfg.api.api_key_env}`. Keep credentials and raw exports out of git.
{langfuse_import}
For JSONL, call the helper below after each finished agent run. Pass its stable trace ID, the
full ordered chat history, and the tool definitions that were visible to the model. Keep the
system prompt, assistant `tool_calls` with their IDs, and the subsequent `tool` messages with
matching `tool_call_id` and exact result contents.
{capture}
Run the agent once with a real tool call, then import the resulting trace:

```sh
autoeval import --source jsonl --path .autoeval/traces.jsonl
```

If the import shows zero replay-capable traces, inspect a record for the tool schemas and an
assistant decision after a user message or tool result. You can still scan and evaluate it.

## Find failures and establish a baseline

```sh
autoeval scan
{generate}autoeval run
```

Open `.autoeval/reports/scan_latest.html` and verify the cited examples before accepting a mode.
{policy} Use `autoeval generate` after reviewing modes to build or refresh checks and cases.
For LLM judges, run `autoeval calibrate` and label traces at `http://127.0.0.1:7777`. Review
failure catch rate and pass accuracy on Held-Out cases before applying a rubric change.
Read the production sample and regression pass rates separately. Commit the reviewed checks,
labels, and regression cases.

## Check a code change without modifying the reference

Use the existing suite when available. In an empty workspace, run
`autoeval discover --path traces.jsonl --json` for offline discovery.
Run `autoeval validate --json` before scoring. Treat inconclusive checks as open questions.
Fix the application in a separate step. Do not change checks, recorded inputs or approved labels
to make the candidate pass.

```sh
autoeval baseline --save main --json
autoeval inputs --offset 0 --limit 10 --json
# Run the application on every page. Write one response per trace_id.
autoeval evaluate --target candidate.jsonl --save patch --json
autoeval compare main patch --html diff.html --json
```

For tool workflows supply full candidate messages, including calls and tool results.
Inspect failures with `autoeval explain patch CASE_ID --json`. Use a fresh name for each
attempt. A new failure, flaky verdict or unverified check blocks the comparison.

## Iterate on a prompt or model

{prompt_paths}

Save the full proposed system prompt as `prompt-candidate.md` at the repository root.
Run replay against the same recorded decisions with the original and the candidate prompt:

```sh
autoeval replay --step
autoeval replay --step --prompt prompt-candidate.md
```

Read the Fixed, Broke, and Flaky cases and the recorded tool evidence. A case is Flaky whenever
its trials disagree. A replay calls the model with the recorded prefix and tool definitions.
It scores each proposed next step without calling the tools. Re-import a fresh run after deploying
an accepted change to verify the full tool loop.
''',
        encoding="utf-8",
    )
    return path
