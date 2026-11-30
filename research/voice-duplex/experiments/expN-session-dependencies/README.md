# ExpN · Session dependencies and revised subtotals

A caller asks for a combined total and a separate rent figure, then corrects which categories belong in the total. The old calculation can finish after the correction. Repeating an unchanged read can occupy a worker while the new total or rent is still pending. On these tapes, component reuse saved six reads. A graph and a flat completion counter using the same component keys produced identical measured results.

## What changed

[ExpL](../expL-session-engine/README.md) submits opaque requests and tracks task revisions, backend attempts, readiness and delivery in the foreground. Its shipped simulator returns one category-period amount per attempt. ExpN keeps the expL engine, event loop and playback simulation and swaps in a backend for compound read-only requests. The backend receives a typed tuple of categories, reads each subtotal on a captured ledger snapshot and emits one aggregate. The foreground still owns task correction, cancellation and speech release. ExpH motivates the late-result and interruption tests. ExpI supplies the alternative of reusing independently keyed subtotals. PR #2 proposes bounded parallel specialists and a structured merge in V11 and typed handoff comparisons in V7. Its documentation describes proposed experiments. [ExpH](../expH/README.md) · [ExpI](../expI-query-reuse/README.md) · [PR #2](https://github.com/indkhan/moneo-voice-lab/pull/2)

All four arms use the same three read slots, FIFO admission, durations, ledger and voice policy. ExpL has six attempt slots. Attempt acknowledgements are disabled for this comparison. Reads drain after cancellation in every arm, so old aggregate results can reach the foreground fence.

| Arm | Scheduling within a request | Revisions |
|---|---|---|
| Serial restart | Read each category in sequence, then sum | Start all reads again |
| Parallel restart | Submit all category reads, sum when the completion counter reaches zero | Start all reads again |
| Flat reuse | Use the same parallel counter | Reuse in-flight or completed reads in this task at the same snapshot |
| Graph reuse | Schedule ready read nodes with `graphlib.TopologicalSorter`, emit once the sum node is ready | Use the same reuse rule |

Serial restart is a constructed opaque-backend control for the same compound request. Component identity uses task, snapshot, period and category within a call. The synthetic ledger has one owner and currency. Aggregate identity still uses its own attempt, task, semantic revision and captured snapshot. A subtotal read can feed an obsolete attempt and a current attempt if its key is identical. Snapshot change prevents reuse across the two ledger versions. [Adapter](backend.py)

## Evaluation

The fixture separates a development smoke test for a single amount from seven scripted evaluation families. It fixes the actions, exact cents targets, and three read-duration multipliers (0.8, 1.0 and 1.5). The scorer treats each complete simulated figure as a release and checks its task, final revision, category label, period and integer cents against a literal oracle. It also counts missing, duplicate, unexpected and truncated figures. All corrections occur before the original amount could finish, so each task has at most one expected complete amount. Latency runs from the endpoint of the final effective request or correction to the end of its amount span. For the ledger-change tape the endpoint remains the original request. [Fixture and split](tapes.py) · [Runner and scorer](run.py)

| Arm | Correct complete figures | p50 / p95 from endpoint | Read jobs | Worker time |
|---|---:|---:|---:|---:|
| Serial restart | 30/30 | 4.703 / 7.507 s | 81 | 78.441 s |
| Parallel restart | 30/30 | 4.383 / 7.507 s | 81 | 78.441 s |
| Flat reuse | 30/30 | 4.099 / 7.507 s | 75 | 74.151 s |
| Graph reuse | 30/30 | 4.099 / 7.507 s | 75 | 74.151 s |

- Relative to parallel restart, both reuse arms improved two figures and tied the other 28. The median paired change was 0 ms. The largest gain was 725 ms. The gap between pooled p50s was 283 ms. The six saved reads came from one completed and one in-flight input at each multiplier.
- At 1.0× service durations, parallel reads delivered the stable joined total at 3.670 s, compared with 5.617 s in the serial control. Rent took 5.047 s from its own endpoint, compared with 2.553 s in the serial control. The earlier join claimed the single playback lane.
- Each reuse arm fenced 11 cancelled or superseded results and resubmitted three attempts following a ledger change. Both inputs were read again on the new snapshot. The explicit cancellation withdrew the combined total while rent completed. The labelled floor-takes caused three playback cuts per arm, including two truncated figures per arm, and all intended figures were eventually delivered.
- All arms had zero wrong, stale, unexpected, duplicate or missed complete figures. All observations for flat and graph reuse matched case by case. [Results and source fingerprints](results.json)

## Decision and scope

Keep task revisions and speech delivery in expL's foreground, and reuse unchanged subtotals by exact component identity. A flat join implements the tested single-stage fan-in. Nested dependencies, selective retry, branch-specific limits and dependency failures could justify a graph comparison of their own.

This is a deterministic synthetic software replay with a logical clock and labelled input. It measures neither scheduler CPU overhead nor acoustic output. Read values and service times are constructed, and interrupted figure fragments are represented only by a count. The scripted frequencies do not estimate caller prevalence. The ledger fixture models two immutable versions and covers no changing permissions, cross-call reuse, multi-currency requests, provider faults or scheduling across calls. No learned model, device capture or human evaluation was used. The first development run exposed a module-name collision with expL's tapes, corrected before running evaluation.

## Reproduce

Recorded on Windows with Python 3.11.9 and an Intel Core i5-12450HX. The runner uses only the standard library and writes a deterministic record of the local sources and fixture. From the repository root:

```powershell
python -B research/voice-duplex/experiments/expN-session-dependencies/run.py --dev
python -B research/voice-duplex/experiments/expN-session-dependencies/run.py --check
```

Use `--write` to regenerate the recorded results. The replay checks that the graph and flat reuse measurements agree for every case and that all arms deliver the expected figures. `--check` compares measurements and source fingerprints with normalized source line endings. The recorded Python version is provenance. A second researcher independently reproduced the output.
