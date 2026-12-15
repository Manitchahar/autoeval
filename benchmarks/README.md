# Offline launch tests

The [recorded results](launch_results.json) come from a wheel installed in a fresh environment on Windows with Python 3.13. Both scripts use the public SDK in temporary workspaces. Neither calls a hosted judge.

## Twelve generated datasets

Run `python benchmarks/launch.py --count 300 --workers 3` from an installed checkout. The two generators use only the standard library. Each writes three versions of each case. The test imports the baseline, discovers checks, freezes the suite, scores two candidates, reloads the saved measurements and compares them by trace ID.

- [Text tasks](launch_text.py) cover invoices, meeting times, ticket routing, recipes, inventory and Python output. These cases include accepted answers. The evaluator ignores differences in case and whitespace.
- [Tool tasks](launch_tools.py) cover false success claims, unverified edits, invalid bookings, overcharging, repeated CI calls and failed warehouse dispatch. They use several provider formats and have no reference answers. The checks use the recorded tool evidence.

The harness expects baseline faults at zero-based positions divisible by five. The first patch repairs all of them and breaks previously passing positions where the remainder after division by eleven is one. The final candidate repairs every fault. The harness requires exact agreement on the affected trace IDs and rejects missing cases, inconclusive scores and unverified checks.

Across 3,600 distinct inputs, the run identified all 720 planted baseline defects and all 276 newly introduced regressions. All 3,600 corrected cases passed. Each version had 3,900 case/check pairs because the coding-claim dataset checks both execution and the assistant's claim. The totals count affected inputs once. The generators produce controlled examples, so the results cannot estimate the accuracy of a deployed agent.

## Six field datasets

Run `python benchmarks/field.py --cache .autoeval/datasets --count 164` from the repository after installation. The script downloads four public files and checks each SHA-256 digest. It never executes downloaded code. The cached files stay local. Every dataset gets a new temporary workspace.

## Observed results

The sample used the first 164 records from each source in file order. This is a reproducible engineering test, not a random estimate of production behavior. The table counts structural defects by trace ID and rule ID. Each injected defect has a known location.

| Source | Eligible records | Injected | Detected | Regression cases |
| --- | ---: | ---: | ---: | ---: |
| [SQuAD 1.1 dev](https://rajpurkar.github.io/SQuAD-explorer/) | 164 | 34 | 34 | 162 |
| [HumanEval](https://github.com/openai/human-eval) | 164 | 34 | 34 | 164 |
| [Taskmaster 2 flights](https://github.com/google-research-datasets/Taskmaster) | 164 | 34 | 34 | 164 |
| [Hermes function calls](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | 140 | 28 | 28 | 140 |
| Generated calendar conversations | 164 | 51 | 51 | 164 |
| Generated billing conversations | 164 | 68 | 68 | 164 |
| **Total** | **960** | **249** | **249** | **958** |

The harness selected turns ending in nonblank assistant text without pending tool calls and required a user message. It excluded 24 Hermes rows. Taskmaster conversations were trimmed to the last assistant turn. Duplicate inputs and failure patterns can share a regression case. For labelled cases the signature also includes accepted answers and recorded completions, so a correct reply cannot hide a wrong one to the same question.

## What was tested

1. Convert public inputs and reference completions to conversations. Measure existing signals before inserting known faults. Three Hermes signals were already present. They remain after restoring the original records and are excluded from the injected count.
2. Replace selected replies with whitespace or inject 90-second latency. Add calendar tool timeouts, billing debits over a recorded balance and calls missing a required argument. Run import, scan, check generation, validation and evaluation.
3. Separately substitute answers from different SQuAD questions on 17 records. The reference check caught those and 17 blank answers in the selected regression cases in the recorded run. Exact matching uses the first annotated answer with case and whitespace normalization. Other valid paraphrases may fail.
4. Restore the original responses. Deliberately break one previously passing answer in each dataset while improving the rest. A paired comparison found the new failure in all six runs.

The field run found all 249 injected structural faults with zero additional signals beyond those already in the sources. The restored Hermes run reports `remaining_failures` for its three pre-existing signals. For billing, 17 missing amounts caused schema failures and left a separate numeric comparison impossible. The harness requires exactly those 17 unknown baseline pairs, all 68 repairs and a fully passing corrected candidate. The paired result stays `inconclusive` because the original amounts are unavailable. The other four restored comparisons passed.

A detector passing these tests can still miss natural mistakes. The harness does not measure open-ended factuality, production precision, human effort, the quality of an online judge, or whether the HumanEval solutions execute correctly. Public source data and these generated conversations are separate from customer traffic.
