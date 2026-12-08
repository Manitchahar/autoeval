# autoeval

**Local-first, observability-agnostic auto-eval engine** — sits on top of your existing tracers (**Langfuse**, **JSONL**, OTel-aligned) so you skip DeepEval plumbing, hand-maintained spreadsheets, and manual staging mocks.

## The Loop

1. `autoeval init` — Pick your local coding-agent harness (**Claude Code**, **Codex**, **Antigravity (`agy`)**, **Copilot CLI**) or Direct API.
2. `autoeval import` — Pull finished traces from Langfuse / JSONL into local SQLite with zero-dependency regex PII redaction and an import-time capability report.
3. `autoeval scan` — Run $0 deterministic checks + failure discovery to surface ranked production failure modes and a static HTML scan report.
4. `autoeval generate` — Review/merge/drop modes, answer 2–3 clarifying questions, and emit git-tracked `checks.yaml` + policy-backed `regression_set.json`.
5. `autoeval calibrate` — Blind human labeling UI (`localhost:7777`) writing to git-tracked `labels.jsonl`, with strict Tune/Held-Out split, TPR/TNR + 95% CI, and 1-click judge calibration.
6. `autoeval run` — Separate **Prod Pass Rate** (random sample, bias-corrected ± CI) and **Regression Pass Rate**, plus idempotent Langfuse score write-back.
7. `autoeval replay --step` — Test a prompt or model change across `k` trials on captured steps (`Fixed / Broke / Flaky` diff).

## 60-Second Zero-Key Demo

```bash
pip install -e .
autoeval demo
```
