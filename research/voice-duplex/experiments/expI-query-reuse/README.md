# Experiment I · Reusing SQLite reads after a spoken-query revision

On a synthetic spending ledger, keeping each month's subtotal let the worker return a verified answer **2.08 ms after the endpoint at the median**, compared with **3.07 ms** for whole-query speculation and **7.42 ms** for endpoint dispatch. Reuse saved 88 of 598 period reads against whole-query speculation. Whole-query speculation had the faster p95 and slightly lower measured CPU use.

## Held-out results

Each policy saw the same 60 traces three times. Times are wall-clock milliseconds from the scheduled endpoint through verification of the returned integer cents. The p95 uses the nearest rank. Counts cover all 180 replays per policy.

| Policy | Ready p50 | Ready p95 | Mean process CPU ms/turn | SQL statements | Period reads | Obsolete at completion | Wrong final answers |
|---|---:|---:|---:|---:|---:|---:|---:|
| Endpoint dispatch | 7.42 | 11.01 | 8.42 | 180 | 345 | 0 | 0 |
| Whole-query speculation | 3.07 | 7.19 | 8.42 | 314 | 598 | 15 | 0 |
| Component reuse | 2.08 | 7.76 | 8.85 | 510 | 510 | 15 | 0 |

The benefit depends on which part of the card changes. Each row below covers five distinct traces replayed three times. The full twelve-family breakdown is in [results.json](results.json).

| Card change | Endpoint p50 ms | Whole p50 ms | Components p50 ms | Period reads, whole / components |
|---|---:|---:|---:|---:|
| Same two months through endpoint | 7.66 | 0.51 | 0.51 | 30 / 30 |
| First month corrected at endpoint | 7.77 | 3.47 | 2.28 | 60 / 45 |
| Second month corrected at endpoint | 7.74 | 3.29 | 2.39 | 60 / 45 |
| Second month added at endpoint | 7.98 | 3.67 | 2.19 | 45 / 30 |
| Ledger snapshot advances at endpoint | 7.50 | 3.20 | 3.56 | 60 / 60 |
| First card arrives at endpoint | 7.56 | 7.52 | 8.28 | 30 / 30 |

A one-month correction let the component policy keep the other month's subtotal. A new account, category or snapshot invalidated both subtotals. Even when both had to be recomputed, earlier reads could warm the SQLite page cache. With the first card arriving at the endpoint, the split plan paid for two separate statements and worker submissions.

## What ran

- **Ledger.** A fixed seed generates 240,000 signed EUR postings over four owners, three accounts, four categories and twelve month buckets. A second batch adds one expense in each of the 576 distinct buckets. The fixture builder separately sums expenses in Python for each snapshot as it generates the postings. The benchmark closes the writer before any replay, opens each reader with SQLite `mode=ro&immutable=1`, and enables `query_only`.
- **Traces.** Inputs are timestamped, typed question cards. The twelve families also cover a single stable month, a display change from totals to difference, two early edits, and a rapid correction followed by a reversion. Development checks use a separate seed and owner. Held-out traces use three other owners and an independent seed, with five cases per family. Both splits share the family definitions. There is no fitted model or threshold sweep. The scheduled endpoint is 18–49 ms after trace start. An endpoint-only trace provides no advance card.
- **Policies.** Endpoint dispatch starts its first SQL statement after the final event. Whole-query speculation starts on the first card and caches its ordered set of periods as one unit. Component speculation starts at the same event and caches each monthly subtotal separately. Both policies can reuse completed or in-flight work, cancel queued work that no longer matches, and retain completed work for reversions within the turn. A running SQLite statement finishes. The worker sees only submitted keys.
- **Read and release.** Each subtotal sums negative postings as positive spend, keyed by owner, account, category, month and ledger snapshot. The snapshot bounds the posting batch visible to SQL. Whole and endpoint policies pack the same scalar aggregates into one ordered `UNION ALL` statement. Component reads use one statement each. All policies reuse raw amounts across presentation-only changes and render the final card's ordered totals or difference. The endpoint is the only release point. The evaluator compares the first released answer with the independent Python oracle. A mismatch records a wrong answer without a readiness time and fails the command.
- **Timing and work.** Events run against a monotonic wall clock with one prestarted worker, a fresh SQLite connection and a turn-local cache per policy replay. Startup, fixture construction and oracle generation precede timing. Policy order rotates within each trace across repetitions. The primary timer includes endpoint scheduling delay, queueing, query execution still needed, assembly and the equality check. The measured p95 endpoint scheduling lag was 0.81–0.96 ms across policies. Process CPU includes dispatch and drainage of obsolete work. On this Windows host CPU accounting is coarse, so the report uses means across replays. Period reads count executed monthly aggregates, including both branches of a whole comparison. The raw output also includes approximate SQLite VM instruction counts in blocks of 1,000.
- **Stale work.** A statement is obsolete at completion if its key is outside the last observed card's requested keys when SQL finishes. This occurred 15 times under each speculative policy. A separate count covers completed statements whose keys are absent from the final answer, including results completed before a later correction. Whole speculation discarded 134 such statements, component reuse 165. A statement can contain one or two months, so period reads give the comparable work unit. The output also records cancelled queued jobs, unused SQL wall time and final units launched on an earlier revision.

## Limits

This measures local finance-query readiness on an immutable synthetic ledger and scripted card arrivals. It excludes audio capture, recognition errors, extraction, authorization-service latency, network calls, speech synthesis and playback. The final card and endpoint are supplied. The experiment cannot estimate time to an audible answer, or how often a real recognizer would supply the wrong final card.

The balanced trace mix gives each family equal weight. Repetition measures timing variability on one host, with a warm OS file cache and a fresh per-turn SQLite connection. Results depend on the index on owner and month, the selected monthly-query decomposition, the short lead times, and the single-worker limit. Snapshot changes select different append batches in one frozen file. Concurrent writers, alternate query plans, multi-currency rules and reuse across turns require separate evaluation.

## Reproduce

From the repository root, run the following with Python 3.10 or later. It uses the standard library and a temporary database.

```powershell
python -B research/voice-duplex/experiments/expI-query-reuse/benchmark.py
```

The command writes [per-replay measurements](runs.csv) and [aggregate measurements](results.json) beside the script. Use `--out DIRECTORY` to keep a separate run. The aggregate includes runtime versions and SHA-256 hashes of the ledger and ordered held-out traces. The recorded run used Python 3.11.9 and SQLite 3.45.1. [Benchmark runner](benchmark.py) · [Ledger, trace generator and oracle](workload.py)

## Independent repeat

Across the same trace and repetition, the median saving from component reuse over whole-query speculation was 0.187 ms in the published run and 0.186 ms on repeat. The 0.99 ms difference between the published policy medians is a different statistic. CPU and p95 rankings reversed on repeat. Both runs verified every final amount. See the [independent scheduling audit](../../scheduling-audit.md) for workload coverage, timing resolution and independent ledger verification.
