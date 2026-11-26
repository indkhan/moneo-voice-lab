# Scheduling and query reuse audit

Reviewed expH at `8f822fd` and expI at `f83a9f6`. Both headline medians reproduce at the precision their experiments support. Two findings change how to use the results. **expH’s scorer accepts some stale or interrupted releases as correct**, although its checked scheduler passed a separate release-time check. **expI’s typical paired advantage for component reuse over whole-query speculation was 0.19 ms**. Its reported 0.99 ms difference between policy medians answers a different question. The p95 and CPU rankings reversed on a second full run.

## expH · What the release gate catches

The standard `--check` reproduced 21 focused tapes and all 256 episodes in each of four profiles. I separately matched deliveries by episode, task and revision and summed each job’s occupied time. On the default profile, guarded delivery beat concurrent final-only on 200 of 336 amounts, tied on 132 and lost on four. Its paired median improvement was 90.5 ms. It occupied 256,877 worker-ms versus 214,664 (+19.7%). Jobs supplying no correct amount consumed 50,805 versus 8,592 worker-ms. The paired improvement fell to 35 ms with fast reads and zero with one worker. With slow cancellation it rose to 214.5 ms while unused work rose to 56,488 worker-ms. These are simulated durations. [Runner and scoring](experiments/expH/run.py) · [Tapes and duration profiles](experiments/expH/scenarios.py)

| Extra probe | Observed result |
|---|---|
| Move each of the four release-time invalidations from 640 ms to 639, 640 and 641 ms. Compare guarded with unchecked delivery. | Guarded suppressed all four old amounts at 639 and 640. Unchecked emitted all eight. At 641 both had already released the original amount at 640. A later query or view revision produced a second answer. A later source update alone did not reopen the answered task. |
| Generate 500 extra tapes with seed 18433, two tasks, 28 draws per tape, tied arrivals, stale versions, scope and view changes, cancellation, speech and source updates. Use 120 ms reads, two slots and 180 ms cancellation. At each actual delivery, independently fold all input events through that timestamp. Check current final intent, revision, source, read identity, cancellation, speech and duplicate delivery. | All 3,401 deliveries across the five checked policies passed. The unchecked control failed on 238 of 894 deliveries. This probe checked emitted answers. It did not establish that every eligible answer eventually arrived. |
| Move only the recorded delivery time of an otherwise correct answer, then run the stock scorer. | On `correction_after_amount`, moving v1 to 651 ms, one millisecond after the v2 final, still scored 2/2 correct. On `playback_only_barge`, moving the first amount to 650 ms, inside the 600–700 ms speech interval, also scored 2/2 correct. Both reported zero invalid amounts. |

The last probe identifies a **scoring gap**. The scorer checks a target’s lower time bound, intent, read identity and current source epoch. It lacks an upper time bound for a superseded target and does not consult speech state. The scheduler itself rechecks the current task at release and invalidates pending playback on speech start. The following reproduces the false passes from the expH directory. An independent release-time state check in the scorer would let both probes serve as regression tests. [Scheduler and playback](experiments/expH/replay.py) · [Scorer](experiments/expH/run.py)

```python
from run import FOCUSED, FOCUSED_PROFILE, POLICIES, run, score

guarded = next(p for p in POLICIES if p.name == "guarded")
for name, at in [("correction_after_amount", 651), ("playback_only_barge", 650)]:
    tape = next(s for s in FOCUSED if s.name == name)
    replay = run(tape, guarded, FOCUSED_PROFILE)
    replay.deliveries[0] = (at, replay.deliveries[0][1])
    counts, _, _ = score(tape, replay)
    print(name, counts["answers_correct"], counts["invalid_amounts"])
```

The mixed run samples 12 of the 21 hand-authored templates, changing tempo and per-key service time. Each policy gets the same draws. The four release races, wrong-final and revision-storm controls sit outside that mix. Zero invalid mixed answers is conditional on its template selection. In the separate wrong-final case, every policy followed the incorrect final period. The replay’s owner key, single-tool allowlist and synthetic amount function test selection and dispatch within a trusted typed input model. They do not exercise a caller’s authority to access an owner, ASR errors, or a device audio buffer. [Experiment and limits](experiments/expH/README.md)

## expI · Measured backend readiness

I reran the default dataset with Python 3.11.9 and SQLite 3.45.1 in a temporary output directory. Both the ledger and ordered-trace SHA-256 hashes matched the published values. I rebuilt expected final cents by scanning persisted ledger rows, grouping expenses by owner, account, category, month and batch, then applying the final card. All 540 published deliveries and all 540 rerun deliveries matched. Independent aggregation of both CSVs reproduced every policy and family summary field, including nearest-rank p95. [Workload](experiments/expI-query-reuse/workload.py) · [Published CSV](experiments/expI-query-reuse/runs.csv) · [Published summary and hashes](experiments/expI-query-reuse/results.json)

| Policy | Published p50 / p95, ms | Rerun p50 / p95, ms | Mean process CPU, published / rerun, ms | Period reads, published / rerun |
|---|---:|---:|---:|---:|
| Endpoint | 7.417 / 11.011 | 7.325 / 10.879 | 8.420 / 7.378 | 345 / 345 |
| Whole query | 3.069 / 7.186 | 3.111 / 7.163 | 8.420 / 9.375 | 598 / 600 |
| Components | 2.081 / 7.760 | 2.136 / 7.090 | 8.854 / 8.594 | 510 / 508 |

Pairing by trace and repetition, components beat whole-query speculation on 106/180 published pairs and 112/180 rerun pairs. The median within-pair saving was 0.187 and 0.186 ms respectively. Taking the median difference within each trace first, components won on 35/60 and 36/60 traces. Against endpoint dispatch the paired median savings were 5.650 and 5.394 ms. Components saved 88 period reads against whole-query speculation in the published run and 92 in the rerun. Both speculative policies performed more reads than endpoint dispatch. Speculation can also warm database pages for a corrected query, so timing alone cannot attribute the whole advantage to reusable values.

The CPU samples were quantized to 15.625 ms increments, including many zeros. Whole-query speculation’s published advantage of 0.434 ms mean CPU and 0.574 ms p95 over components did not persist. Both CPU time through worker drain and readiness through integer verification are well-defined here. Neither measures when a listener hears the amount. [Timing and work accounting](experiments/expI-query-reuse/benchmark.py)

### Endpoint, scope and overlap probes

I used the ordinary replay entry point with a 10,000-row first batch. A starting card requested months `(2, 5)` for owner 1, account 2, category 3, snapshot 1.

- All three policies correctly handled a switch to owner 2 and snapshot 2 combined with reversed months and a difference view. They also passed isolated reversed-order difference and duplicate-month `(5, 5)` endpoints.
- I held the first speculative worker at entry until the coordinator observed the changed owner/snapshot card. Both speculative policies finished one obsolete statement and returned the verified **−343,859 cents**. Components cancelled one queued old month. Whole-query speculation had one running statement and nothing queued to cancel.
- As a negative control I forced submitted keys to snapshot 1 while the endpoint requested snapshot 2. Every policy returned the old pair of 267,922 and 403,887 cents against expected values of 268,299 and 404,612. The evaluator flagged each mismatch and withheld its readiness time. The oracle detects a bad result in this benchmark. It is not an online release guard.

The coordinator receives the endpoint as the last card, waits for the selected futures and renders once. No later correction or cancellation can arrive during that wait in this harness. The overlap probe tests draining an obsolete read while the final one is selected. A live release race after the supplied endpoint remains unmeasured. [Replay loop and key construction](experiments/expI-query-reuse/benchmark.py)

### What was held out

expI has 12 development traces for owner 0 and 60 evaluation traces for owners 1–3, with separate generator seeds. The 12 families, generator, ledger and query shape are shared. Each evaluation trace placed every policy first, second and third exactly once across its three repetitions. The worker receives keys only. The evaluator precomputes expected cents and never passes them into dispatch. This is a test on new parameter draws from known families. There are five distinct cases per family, with three timing samples per case. The 180 observations per policy cannot establish performance on 180 independent requests or on held-out speakers. [Trace generator](experiments/expI-query-reuse/workload.py) · [Run ordering](experiments/expI-query-reuse/benchmark.py)

## Reproduction

From the repository root, these commands exercise the two full harnesses and preserve the checked-in measurements.

```powershell
python -B research/voice-duplex/experiments/expH/run.py --check
$auditOutput = Join-Path $env:TEMP ("moneo-scheduling-" + [guid]::NewGuid())
python -B research/voice-duplex/experiments/expI-query-reuse/benchmark.py --out $auditOutput
```

The first independent ledger-scan attempt left its read connection open at temporary-directory cleanup on Windows. Rerunning with an explicit connection close completed the scan and both CSV comparisons. The probe changes were confined to in-memory objects. Neither checked-in result file was regenerated.
