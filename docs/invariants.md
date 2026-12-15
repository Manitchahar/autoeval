# AutoEval invariant report

The original local audit listed 57 identifiers, although its summary counted 55. The ledger below keeps all 57, including claims that turned out to be false. Each row points to an executable property. Additional properties cover later bug fixes.

## Reproduce the checks

Run these commands from a checkout with Python 3.11+ and the development dependencies. The optional proof script installs its pinned solver in an isolated environment through uv.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m pytest -q -k properties --hypothesis-seed=20260401
uv run --no-project verification/prove.py
```

The eight property modules contain 159 Hypothesis tests and seven ordinary tests. Each generated test searches a defined input domain and shrinks failures. The [comparison tests](../tests/test_properties_gates.py) also enumerate all 32 combinations of two single-check outcomes and the verification flag. A successful search cannot establish the absence of bugs outside its domain.

### What the solver establishes

[The Z3 script](../verification/prove.py) checks that each set of assumptions is satisfiable, then asks for a counterexample to its claim. All 11 negated claims are unsatisfiable. A timeout or an unknown result fails the script.

- **STAT-1, STAT-2 and STAT-6** cover Wilson containment, clamping and the smoothed proportion lying strictly between zero and one for positive sample size. The interval model assumes a nonnegative margin. It does not establish empirical coverage.
- **STAT-3** covers recovery under the binary error model and monotonicity after clamping. The sum of sensitivity and specificity must exceed 1.05. Recovery assumes the two error rates are known and stable.
- **STAT-5, LBL-3 and RE-5** cover confusion-cell membership, the one-way transition into tuning and the partition of decided replay trials for positive trial counts.
- **PAIR-1 and PAIR-2** cover the base and inductive step for all trials passing implying some trial passes, and the decision rule for a clean comparison. Joint success requires all checks to pass on the same trial.

These proofs use mathematical reals, integers and booleans. Floating-point operations, file writes, distributed services, model quality and the translation from the Python implementation to the formulas are outside the proof. The tests below exercise the implementation directly.

## Historical bug families

| Changes | Reproducible checks |
| --- | --- |
| Initial import, storage, redaction and scanner fixes through `389a6d1` | [Original properties](../tests/test_properties.py), [ingestion](../tests/test_properties_ingestion.py) and [cross-module checks](../tests/test_properties_contracts.py) exercise parallel calls, malformed records, score export, pagination, report escaping, prompt privacy and time ordering. |
| Calibration and split isolation in `e21fe21` and `1171578` | [Calibration properties](../tests/test_properties_calibration.py) and [server integration tests](../tests/test_calibration_isolation.py) exercise label changes, stale previews and exclusion of examples. |
| Gate and SDK changes in `bbbaa4c`, `2146db1` and `9e626e2` | [Gate properties](../tests/test_properties_gates.py) and [SDK checks](../tests/test_properties_contracts.py) cover suite drift, empty inputs, alignment, altered references, paired deltas and legacy runs. |
| Coding checks, codebook and checklist changes in `1176b55`, `ab1c7b1` and `a488ba7` | [Discovery](../tests/test_properties_discovery.py), [primitives](../tests/test_properties_primitives.py) and [judges](../tests/test_properties_judges.py) exercise generated challenges, caps, ordering, provenance and checklist scoring. |
| Review fixes in `97da233`, `cbb15a2` and `7a6f846` | The same suites exercise claim wording, multi-line quotes, stable identifiers, evidence ordering and abstentions. [SDK regression cases](../tests/test_false_passes.py) exercise the saved verdicts end to end. |

## Concrete counterexamples retained

- A later assistant reply changed the score for an unchanged replayed turn. Replay now scores the selected step on both sides.
- A budget cut stopped inspection after two calls while five traces were recorded as inspected. Uninspected traces cannot become passing examples when discovery supplies an inspection set.
- A missing status inside a JSON string passed the tool check. A bare tool error or explicit HTTP 4xx now fails, and an unreadable execution status leaves the outcome unknown.
- A judge always returning the same verdict passed invariance probes. Live gating requires contrasting decisions or a successful sensitivity probe alongside independent calibration.
- A constant bootstrap sample of 0.1 could produce an inverted interval. A Wilson target one representable number below the observed rate could make a linear search impractical. The interpolation now stays within its endpoints and label counts use exact arithmetic.
- With 1,076 discordant pairs all in one direction, the exact McNemar probability falls below the representable range. The reported value saturates at the smallest positive float.

## Audit ledger

The property name in each row is searchable with `pytest -k`. The rows describe the contract actually tested. Some original claims were stronger than the intended behavior.

| ID | Contract or counterexample | Property |
| --- | --- | --- |
| STAT-1 | Wilson bounds contain the observed proportion for positive n. | [`test_wilson_interval_contains_rate_and_nests_in_z`](../tests/test_properties_calibration.py) |
| STAT-2 | Corrected rates and interval endpoints stay ordered in [0,1]. | [`test_rogan_gladen_intervals_and_monotonicity`](../tests/test_properties.py) |
| STAT-3 | Recovery assumes known binary error rates. Increasing the raw pass count cannot decrease the corrected rate. | [`test_rogan_gladen_perfect_judge_equals_raw`](../tests/test_properties.py) |
| STAT-4 | Continuity is false. With half passing and TPR 0.8, changing TNR from 0.25 to 0.251 switches the estimate from 0.5 to 1 at the guard. | [`test_correction_cutoff_is_an_explicit_discontinuity`](../tests/test_properties_contracts.py) |
| STAT-5 | Each scored label enters one confusion cell. Skips and abstentions contribute no agreements. | [`test_judge_metrics_conserve_counts_and_never_score_abstentions`](../tests/test_properties_calibration.py) |
| LBL-1 | Distinct scored traces are partitioned without overlap. | [`test_calibration_label_history_splits_distinct_traces_and_stratifies`](../tests/test_properties.py) |
| LBL-2 | Pinned and example constraints determine the feasible split size. | [`test_pinned_split_respects_pins_examples_and_exact_held_out_size`](../tests/test_properties_calibration.py) |
| LBL-3 | A trace used for tuning or as a judge example cannot enter Held-Out later. | [`test_multi_round_calibration_never_moves_tune_evidence_into_held_out`](../tests/test_properties_calibration.py) |
| LBL-4 | A later skip does not retract a decision. The newest scored label wins. | [`test_latest_label_prefers_scored_then_newest`](../tests/test_properties_calibration.py) |
| LBL-5 | Naive timestamps are treated as UTC during label selection. | [`test_mixed_timestamp_history_prefers_newest_decision_over_skip`](../tests/test_properties_contracts.py) |
| OPT-1 | Only tuning disagreements reach the rewrite prompt. | [`test_rewriter_sees_only_tune_disagreements_and_never_held_out`](../tests/test_properties_contracts.py) |
| OPT-2 | Rejected previews leave the checks file byte-identical. Atomic replacement and an in-process lock do not serialize separate processes. | [`test_apply_refuses_abstained_or_incomplete_held_out_and_leaves_file_untouched`](../tests/test_properties_calibration.py) |
| SRV-1 | Queue responses and ordering stay blind to cached verdicts. | [`test_calibration_queue_is_blind_even_with_cached_verdicts`](../tests/test_properties.py) |
| SRV-2 | Clients cannot supply their own held-out measurements to the apply endpoint. | [`test_calibration_apply_without_server_preview_cannot_persist_client_metrics`](../tests/test_properties.py) |
| RED-1 | Repeated redaction of supported trace fields preserves placeholders. | [`test_redaction_is_complete_consistent_injective_and_idempotent`](../tests/test_properties.py) |
| RED-2 | The Luhn check distinguishes generated valid and invalid ASCII card numbers. | [`test_redaction_distinguishes_luhn_valid_and_invalid_cards`](../tests/test_properties.py) |
| RED-3 | Nested keys, tool diagnostics and selected text are covered. The raw local record remains sensitive. | [`test_redaction_covers_pii_in_nested_tool_object_keys`](../tests/test_properties.py) |
| RED-4 | Card substitution preserves surrounding whitespace. | [`test_redaction_preserves_whitespace_and_normalizes_format_variants`](../tests/test_properties_ingestion.py) |
| RED-5 | Supported phone and secret formats are normalized. Pattern coverage is necessarily incomplete. | [`test_redaction_preserves_whitespace_and_normalizes_format_variants`](../tests/test_properties_ingestion.py) |
| RED-6 | Custom patterns tested here preserve existing tokens. Arbitrary regular expressions have no general idempotence guarantee. | [`test_redaction_custom_patterns_protect_placeholders_and_stay_idempotent`](../tests/test_properties_ingestion.py) |
| PRM-1 | Generated malformed parameter combinations return verdicts or validation errors. Trusted Python plugins remain outside this boundary. | [`test_primitive_handles_malformed_yaml_config_without_raising`](../tests/test_properties.py) |
| PRM-2 | Recorded executions and message calls are merged once per matched call. Missing results remain unknown. | [`test_partial_tool_records_preserve_exact_call_count_and_missing_evidence`](../tests/test_properties_contracts.py) |
| PRM-3 | A target before its source is still checked. Missing or nonfinite numeric evidence cannot pass. | [`test_bound_applies_in_either_order_and_unknown_values_never_pass`](../tests/test_properties_contracts.py) |
| PRM-4 | Addresses and null error fields do not establish a tool failure. | [`test_benign_numbers_and_null_error_fields_are_not_failures`](../tests/test_properties_primitives.py) |
| PRM-5 | A false JSON schema rejects every sampled argument object. | [`test_boolean_schema_false_rejects_every_argument_object`](../tests/test_properties_contracts.py) |
| JDG-1 | Known sensitive patterns in the judge transcript are removed. Unknown identifiers may survive. | [`test_jdg1_format_trace_for_judge_never_leaks_raw_pii`](../tests/test_properties_judges.py) |
| JDG-2 | Boolean verdicts and integer steps are parsed separately. | [`test_jdg2_string_false_never_parses_true_and_bool_step_is_none`](../tests/test_properties_judges.py) |
| RUN-1 | Production and regression samples may overlap. Each shared verdict is evaluated and exported once. | [`test_overlapping_pools_score_and_export_each_decision_once`](../tests/test_properties_gates.py) |
| RUN-2 | The class counts cannot be guessed from the total. Missing counts cannot authorize calibration. | [`test_legacy_calibration_metadata_without_split_counts_is_not_rejected_as_inconsistent`](../tests/test_properties_judges.py) |
| LLM-1 | Demo routing follows instructions independently of embedded trigger words. | [`test_llm1_demo_judge_routing_isolated_from_trace_content`](../tests/test_properties_judges.py) |
| LLM-2 | The combined demo rubric enforces both timing and timeout rules. | [`test_llm2_demo_judge_combined_rubric_enforces_45m_and_timeout`](../tests/test_properties_judges.py) |
| LLM-3 | Nested JSON before an amount cannot hide it from the demo judge. | [`test_llm3_demo_judge_reads_amount_past_nested_json`](../tests/test_properties_judges.py) |
| ST-1 | Failure modes belong to a scan. Upserts refresh trace columns. | [`test_store_scan_failure_modes_are_isolated_and_updatable`](../tests/test_properties_ingestion.py) |
| ST-2 | Persisted trace content round-trips for generated records. | [`test_store_upsert_refreshes_metadata_and_roundtrips`](../tests/test_properties_ingestion.py) |
| ST-3 | Generated database operations release their connections before cleanup. | [`test_sqlite_closes_every_connection_before_directory_cleanup`](../tests/test_properties.py) |
| ST-4 | Stored UTC times retain ordering across offsets and microsecond ties. | [`test_store_chronological_ordering_mixed_offsets_and_microseconds`](../tests/test_properties_ingestion.py) |
| IM-1 | Equivalent provider formats preserve parallel call and result identities. | [`test_parallel_out_of_order_tool_results_are_equivalent_across_formats`](../tests/test_properties_ingestion.py) |
| IM-2 | Empty pages can have successors. Repeated cursors terminate traversal. | [`test_langfuse_pagination_stops_on_empty_none_and_cyclic_cursors`](../tests/test_properties_ingestion.py) |
| IM-3 | Score IDs are stable for each upstream trace, check and rubric version. | [`test_langfuse_score_ids_are_stable_across_runs_and_distinct_across_keys`](../tests/test_properties.py) |
| IM-4 | Replay capability requires tools and a selectable step. | [`test_capability_can_replay_step_matches_find_replay_step_index`](../tests/test_properties_ingestion.py) |
| SC-1 | The deterministic scan sees planted errors anywhere in the input. | [`test_scanner_pass1_finds_planted_error_at_any_timeline_index`](../tests/test_properties.py) |
| SC-2 | Budgeted samples cover integer timeline strata without duplicate IDs. | [`test_pass2_sampling_under_budget_and_stratum_invariants`](../tests/test_properties_discovery.py) |
| SC-3 | Root causes precede downstream symptoms in generated cluster rankings. | [`test_cluster_findings_ranking_prefers_root_causes_over_downstream_symptoms`](../tests/test_properties_discovery.py) |
| SC-4 | Generated content is escaped in static reports. | [`test_scan_report_escapes_generated_content_and_supports_both_signatures`](../tests/test_properties.py) |
| SC-5 | Empty report inputs render without division by zero. | [`test_scan_report_escapes_generated_content_and_supports_both_signatures`](../tests/test_properties.py) |
| SC-6 | Offset timestamps are rendered in UTC. | [`test_scan_report_converts_offset_timestamps_to_utc`](../tests/test_properties.py) |
| SC-7 | The two supported report call signatures render generated inputs. | [`test_scan_report_escapes_generated_content_and_supports_both_signatures`](../tests/test_properties.py) |
| GE-1 | Generated checks never request custom Python. Only run hand-edited Python checks in trusted workspaces. | [`test_generate_checks_never_emits_custom_python_and_preserves_1_to_1_mode_mapping`](../tests/test_properties_discovery.py) |
| GE-2 | Supported check files round-trip through YAML without changing the judge fingerprint. | [`test_checks_yaml_roundtrip_preserves_model_and_fingerprint`](../tests/test_properties_discovery.py) |
| GE-3 | Case and trace IDs stay unique and mode caps hold. Overlapping modes can leave a mode without a case. | [`test_regression_set_per_mode_cap_and_uniqueness`](../tests/test_properties_discovery.py) |
| GE-4 | Generated replay indices refer to valid positions in the message list. | [`test_regression_set_replay_step_index_matches_replayable_position`](../tests/test_properties_discovery.py) |
| RE-1 | Missing tool definitions prevent replay even when capability metadata claims otherwise. | [`test_replay_skips_traces_without_tool_definitions_even_when_marked_capable`](../tests/test_properties.py) |
| RE-2 | Replay chooses a valid assistant position after user or tool input. | [`test_replay_step_is_last_assistant_after_user_or_tool`](../tests/test_properties.py) |
| RE-3 | Constructing a replay candidate preserves the original trace and stored redactions. | [`test_replay_candidate_keeps_import_time_redactions_and_does_not_mutate_original`](../tests/test_properties.py) |
| RE-4 | A new prompt reuses known built-in placeholders without assigning them to a different value. | [`test_replay_prompt_preserves_distinct_placeholders_from_history`](../tests/test_properties_contracts.py) |
| RE-5 | The comparison uses the chosen step on both sides. Decided trial outcomes have disjoint categories. | [`test_replay_uses_the_chosen_step_and_partitions_trials`](../tests/test_properties_gates.py) |
| RE-6 | Explicit CLI targeting can select a stored trace outside the regression set. | [`test_replay_cli_trace_supports_any_stored_trace_outside_the_regression_set`](../tests/test_properties.py) |

## Remaining limits

The audit tracks the recorded contracts and regression families in this repository. It cannot enumerate every implicit assumption. Visual styling, platform-specific process behavior and third-party reliability still need separate checks. The calibration cache assumes stored inputs are stable within a session. Custom clients should expose a distinct calibration identifier when their implementation changes behind an unchanged model name. Mode-specific requirements and semantic checks apply only to their assigned cases and general controls. A missing requirement can let a real regression escape.

[The dataset runs](../benchmarks/README.md) use known interventions. They do not measure production accuracy, arbitrary prompt-injection resistance or agreement with independent reviewers on real traffic.
