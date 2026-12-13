# Offline field test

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

1. Convert public inputs and reference completions to conversations. Measure existing signals before inserting known faults. Four Hermes tool-error signals were already present and are excluded from the injected count.
2. Replace selected replies with whitespace or inject 90-second latency. Add calendar tool timeouts, billing debits over a recorded balance and calls missing a required argument. Run import, scan, check generation, validation and evaluation.
3. Separately substitute answers from different SQuAD questions on 17 records. The reference check caught those and 17 blank answers in the selected regression cases in the recorded run. Exact matching uses the first annotated answer with case and whitespace normalization. Other valid paraphrases may fail.
4. Restore the original responses. Deliberately break one previously passing answer in each dataset while improving the rest. A paired comparison found the new failure in all six runs.

A detector passing these tests can still miss natural mistakes. The harness does not measure open-ended factuality, production precision, human effort, the quality of an online judge, or whether the HumanEval solutions execute correctly. Public source data and these generated conversations are separate from customer traffic.
