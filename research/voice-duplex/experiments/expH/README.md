# ExpH · Versioned speculative reads

Test how much useful-answer latency can be saved by starting a read on a partial intent, and what it costs when that intent changes or another task needs a worker. This extends the [end-to-end spike](../spike-end-to-end/) with synthetic read workers and independent task lifecycles. The spike's thinking-model stand-in ran without tools.

## Reproduce

Run from the lab repository root with Python 3.10 or later. The recorded run used Python 3.11.9. The harness uses the standard library and makes no network calls.

```powershell
python -B research/voice-duplex/experiments/expH/run.py --check
python -B research/voice-duplex/experiments/expH/run.py --trace same_read_revision_at_amount --policy guarded
python -B research/voice-duplex/experiments/expH/run.py --trace same_read_revision_at_amount --policy unchecked_delivery
```

`--check` runs the assertions and compares the output to [results.json](results.json). `--write` regenerates the result file. [scenarios.py](scenarios.py) contains the tapes, independent answer targets, workload weights and seed `20261126`. The experiment uses 21 focused tapes and the same 256 episodes across four profiles. Each episode varies tape timing by 80–125% and assigns reproducible read durations by episode and read key. Policies in a profile see identical input events and service times, even when their dispatch order differs.

## What the replay models

- Each task has a monotonic semantic revision, a tentative or final typed intent, and a task-scoped cancellation state. An older callback or duplicate final cannot replace the current revision. An unresolved status request, correction or cancel produces a clarification and leaves both active tasks alone. A barge-in abandons pending playback while independent reads continue.
- Typed intents can change without invalidating the underlying read. A result can be reused by multiple tasks or across revisions if owner, tool, query parameters and source revision match. The completed-result cache lives within one episode. A read can still finish after cancellation was requested. Its result can enter the cache if its source revision is current. The worker accepts only the synthetic spending-total tool. Direct dispatch of a proposal or an unregistered tool raises an error.
- Completed reads stay private until a task has a final intent. The single playback lane then takes 120 ms to reach the simulated amount. On release, the conductor checks the task's revision, final intent, cancellation state and the result's source revision again. At equal timestamps the replay processes input before completion and playback. A correction received after release can trigger a new answer.
- The scorer compares emitted task, revision, intent, read identity and snapshot with the answer targets and source events on the tape. It checks the amount against the same deterministic synthetic value function the worker uses, so the oracle can expose incorrect result selection and publication. It cannot validate financial arithmetic.

## Policy comparison

All policies share the read cache and playback checks except the focused `unchecked_delivery` control, which omits the last check at amount release. Final serial has one read worker. Final only uses all available workers and starts after a final event. Eager offers every runnable partial for immediate admission. Stable waits until a partial intent has held for 250 ms. Guarded adds one slot reserved from speculative admission. All policies prioritize queued confirmed reads when a slot becomes free.

The default profile has two workers, 340–900 ms read durations and a 180 ms cancellation delay. Each row covers 336 expected amounts, all delivered correctly in this workload. Latency runs from the final event to amount release, including playback wait. Worker time sums simulated occupied slots, including cancellation drain. Unused worker time includes all jobs that contributed to no correct delivery. A job receives credit once even if several answers use it.

| Policy | Median / p95 amount latency | Worker time | Unused worker time | Answers faster / slower than final only |
|---|---:|---:|---:|---:|
| Final serial | 847 / 1,590 ms | 214.7 s | 4.00% | 11 / 82 |
| Final only | 791.5 / 1,093 ms | 214.7 s | 4.00% | 0 / 0 |
| Eager | 264.5 / 1,177 ms | 268.4 s | 23.22% | 242 / 28 |
| Stable | 505 / 1,300 ms | 256.9 s | 19.78% | 198 / 32 |
| Guarded | 547.5 / 1,022 ms | 256.9 s | 19.78% | 200 / 4 |

The median of the paired changes was **−359 ms for eager** and **−90.5 ms for guarded**. Guarded used 19.7% more worker time than final only. In the targeted contention tape, two tentative reads competed with a newly confirmed task. That task's amount arrived after 540 ms with final only and guarded, 690 ms with eager, and 870 ms with stable. In the fast-read profile (25–90 ms reads), guarded saved only 35 ms at the paired median and left p95 at 258 ms. With one worker, the reservation made guarded behave exactly like final only.

With 800 ms cancellation delay, guarded had 108 reads complete after a cancellation request, up from 23 in the default profile. Its median amount arrived sooner (503.5 vs. 547.5 ms), while unused worker time rose to 21.51%. The replay allows a still-valid result to be reused after a cancellation request, and both the available capacity and remaining workload affect the timing. These figures do not establish a benefit from delaying cancellation.

## What broke and what held

- **Release is a separate decision from preparing speech.** The unchecked control emitted an invalid amount on all four injected races at release: a changed query, a reply-only revision with the same read key, a task cancellation, and a data revision. Each checked policy dropped all four pending amounts. The reply-only revision reused its single fetch. Both policies that use and policies that skip speculation need this check.
- **An internally consistent final can still be wrong.** Every policy emitted the wrong amount on the tape where the final intent named the wrong period. Versioning can verify agreement with the current intent, but the final intent itself needs independent evidence. The separate late-correction tape verified that an older revision arriving after the new final was ignored.
- **A reserved slot limits contention, but speculative work can accumulate.** A revision storm spent 3,720 worker-ms under guarded, compared with 420 under final only. All policies took 540 ms from final to amount. Guarded aborted repeated reads before the cache could fill. Eager sometimes let a cancelled read finish, reused those results on later revisions and spent 2,100 worker-ms. A stability window is insufficient as a per-task work budget.
- **Shared work needs task-scoped ownership.** Cancelling one of two tasks attached to a running read did not cancel the other task's answer. A playback-only barge-in abandoned the queued amount and left both reads alive. Identical query parameters in two fabricated owner scopes required two reads. A read that turned into a proposal spent speculative worker time and emitted no amount.

## Limits and next gate

The arrival times, durations, routing decisions, stability window and workload frequencies are constructed. These results measure the conductor under those assumptions. They establish neither production rates nor the latency of an actual read, model or voice response. Final intent parsing, task-reference resolution and barge-in detection enter as labelled events. The simulated output is an atomic amount, with no model of already buffered device audio or the effect of a stale lead-in. Tie ordering assumes the conductor has received the invalidation before the output boundary. In a live call, transport and audio buffering can reverse that order.

The cache has one synthetic source epoch per episode. A real worker would need an authoritative snapshot and the full authorization and dependency scope in its cache key. The replay also assumes bounded read and cancellation times. It covers no hangs, provider throttling, retries, changing permissions, cache expiry, cross-call sharing, or quota enforcement. The voice lane does not speak status or clarification messages, and the scheduler does not model fairness between calls. Completion during cancellation is deliberately permitted, so connector behavior may change the results materially.

For the next text-only QA slice, keep concurrent final-only reads as the baseline. Replay the same tapes through a real read-only QA adapter and record observed read, cancel and playback-queue timing. For slower adapters, test reserved capacity and a per-task work budget together. Human-audio testing can then measure endpoint and task-reference errors, whether a correction reaches the playback boundary in time, and whether users hear a stale lead-in or amount.
