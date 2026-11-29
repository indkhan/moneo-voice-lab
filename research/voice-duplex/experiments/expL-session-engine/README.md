# ExpL · Backend-agnostic foreground engine and session manager

A deterministic replay of the foreground controller described in the [plan](../../../../plan.md#architecture). It holds conversation itself, delegates work through a generic backend protocol, runs up to six background tasks, and is scored on what the caller actually hears. This is a **synthetic event replay**: listening events are labelled, the backend is simulated, and speech is timed text at 15 characters per second. No audio, recognizer or model is involved.

## Pieces

| File | Role |
|---|---|
| [protocol.py](protocol.py) | Generic `Backend` contract: `submit`, `cancel`, optional `revise`; events tagged with attempt and task revision. Requests are self-contained text plus optional slots, so any reasoning system can implement it. |
| [engine.py](engine.py) | Foreground controller, session manager and delivery queue. Every behaviour that competes is a `Policy` knob. |
| [sim.py](sim.py) | Event clock, simulated backend (heavy-tailed, out-of-order, duplicates 5%, failures 3%, late results after cancel, ledger revisions), playback lane with per-figure gating. |
| [harness.py](harness.py) | Replays a tape. Callers can speak at fixed times, after a gap while politely waiting up to 4 s for the assistant, or in reaction to something they hear (the n-th figure, a clarification). |
| [score.py](score.py) | Independent scorer. Reads only the realized caller log (including whom an ambiguous phrase meant), ledger times and heard figures. Engine state is never read. |
| [tapes.py](tapes.py) | 19 focused tapes and a seeded generator of mixed calls (1–6 tasks, small talk, corrections, cancels, resumes, branches, status checks, ambiguous references, stops, backchannels and corrections during a figure, ledger changes). |

The engine keeps three lifecycles apart. Speech can be cut without touching a task. A task has its own revision, branch parent, cancel and resume state. Delivery tracks which figures were completely heard. Results pass a revision fence: they are accepted only from the current attempt and revision, checked again when an utterance starts, and checked again just before each figure plays. Results that land after a cancel are kept for a possible resume.

## Frozen before the first run

Generated dev seeds 0–199, evaluation seeds 1000–1499, three backend profiles (default: read median 0.9 s, investigation 2.8 s; slow: ×3; deep: ×10 with cancel 1.5 s), the scorer and the metrics below. Policies were added after looking at traces from dev and focused tapes. Two harness corrections were made after the first full run, both before any policy comparison was reported: callers had talked over the assistant on a fixed clock, and a 180 s run cap hid slow tasks. Evaluation seeds are new draws from the same generator families, not new families.

A figure counts as **delivered** if the label, period and integer-cent amount completely reached playback after the caller's last change to that task, and match the ledger version current at the time. A figure for a superseded revision or a cancelled task is **stale**. A figure that changed less than 700 ms before (endpoint plus transport) counts as a race, not stale. **Truncated** figures started but were cut. Latency runs from the end of the caller's last change to the end of the complete figure.

## Results

**default profile, 500 held-out generated calls**

| Policy | Missed / tasks | Stale or wrong heard | Truncated figures | Median / p95 to complete figure (s) | Small-talk reply median (s) | Talk-over (s/call) | Backend attempts |
|---|---:|---:|---:|---:|---:|---:|---:|
| serial | 4 / 1740 | 0 | 1442 | 24.2 / 45.1 | 3.8 | 2.27 | 2569 |
| interrupt_cancels | 1154 / 1739 | 0 | 1201 | 7.0 / 40.2 | 0.7 | 1.73 | 3011 |
| concurrent_unfenced | 40 / 1740 | 57 | 1450 | 24.2 / 45.4 | 3.8 | 2.29 | 2503 |
| delegate_everything | 4 / 1740 | 0 | 1437 | 24.0 / 44.9 | 3.9 | 2.27 | 3576 |
| concurrent_naive_barge | 4 / 1740 | 0 | 1666 | 27.4 / 47.9 | 3.8 | 1.61 | 2580 |
| concurrent_no_redeliver | 1013 / 1740 | 1 | 1223 | 9.6 / 23.2 | 1.9 | 1.84 | 2563 |
| concurrent_guess_ref | 59 / 1748 | 35 | 1467 | 24.0 / 44.8 | 3.8 | 2.30 | 2569 |
| concurrent | 4 / 1740 | 0 | 1444 | 24.2 / 45.3 | 3.8 | 2.27 | 2570 |
| ack_coalesce | 4 / 1740 | 0 | 1033 | 16.3 / 33.7 | 3.8 | 1.88 | 2570 |
| ack_none | 4 / 1739 | 0 | 1028 | 10.8 / 26.5 | 3.7 | 1.51 | 2577 |
| ack_brief | 4 / 1739 | 0 | 858 | 11.5 / 28.8 | 3.7 | 1.56 | 2578 |
| conversation_first | 4 / 1740 | 0 | 1696 | 26.5 / 52.2 | 0.7 | 2.34 | 2574 |
| order_request | 12 / 1740 | 0 | 1436 | 24.3 / 46.2 | 3.8 | 2.25 | 2571 |
| batch3 | 4 / 1740 | 0 | 1529 | 24.3 / 45.9 | 5.2 | 2.35 | 2571 |
| yield700 | 4 / 1737 | 0 | 532 | 32.8 / 54.1 | 5.6 | 0.55 | 2589 |
| speculative | 4 / 1740 | 0 | 1453 | 24.0 / 45.6 | 3.8 | 2.28 | 2855 |
| speculative_revise | 4 / 1740 | 0 | 1461 | 24.1 / 45.5 | 3.8 | 2.28 | 2854 |
| combined | 5 / 1740 | 0 | 605 | 28.7 / 50.4 | 0.7 | 0.67 | 2889 |
| combined_no_yield | 4 / 1740 | 0 | 1234 | 15.6 / 39.9 | 0.7 | 1.98 | 2855 |
| lean | 5 / 1740 | 0 | 1005 | 12.4 / 29.8 | 0.7 | 1.61 | 2864 |

**deep backend profile, 500 held-out generated calls**

| Policy | Missed / tasks | Stale or wrong heard | Truncated figures | Median / p95 to complete figure (s) | Small-talk reply median (s) | Talk-over (s/call) | Backend attempts |
|---|---:|---:|---:|---:|---:|---:|---:|
| serial | 1 / 1739 | 0 | 863 | 42.7 / 137.3 | 1.8 | 1.24 | 2344 |
| interrupt_cancels | 1169 / 1740 | 0 | 599 | 17.6 / 65.2 | 0.7 | 0.85 | 2779 |
| concurrent_unfenced | 12 / 1740 | 21 | 1063 | 29.8 / 67.3 | 3.2 | 1.58 | 2494 |
| delegate_everything | 1 / 1739 | 0 | 1002 | 29.8 / 67.3 | 9.2 | 1.54 | 3510 |
| concurrent_naive_barge | 1 / 1740 | 0 | 1289 | 32.7 / 67.5 | 3.6 | 1.12 | 2517 |
| concurrent_no_redeliver | 671 / 1740 | 1 | 827 | 23.1 / 73.2 | 0.7 | 1.21 | 2510 |
| concurrent_guess_ref | 59 / 1748 | 46 | 1051 | 29.2 / 66.2 | 3.1 | 1.57 | 2512 |
| concurrent | 1 / 1740 | 0 | 1037 | 29.7 / 67.2 | 3.1 | 1.55 | 2515 |
| ack_coalesce | 1 / 1739 | 0 | 767 | 25.9 / 65.7 | 2.7 | 1.27 | 2516 |
| ack_none | 1 / 1739 | 0 | 706 | 22.8 / 65.2 | 1.6 | 0.95 | 2512 |
| ack_brief | 1 / 1739 | 0 | 691 | 23.5 / 65.2 | 1.7 | 1.00 | 2511 |
| conversation_first | 1 / 1740 | 0 | 1187 | 31.7 / 69.3 | 0.7 | 1.61 | 2516 |
| order_request | 4 / 1739 | 0 | 869 | 38.4 / 100.1 | 1.8 | 1.25 | 2514 |
| batch3 | 1 / 1740 | 0 | 1078 | 29.4 / 67.5 | 3.1 | 1.59 | 2515 |
| yield700 | 1 / 1739 | 0 | 526 | 34.9 / 68.7 | 4.6 | 0.55 | 2513 |
| speculative | 2 / 1740 | 0 | 1040 | 29.8 / 66.4 | 3.2 | 1.57 | 2795 |
| speculative_revise | 2 / 1740 | 0 | 1057 | 29.4 / 65.2 | 3.5 | 1.60 | 2796 |
| combined | 2 / 1740 | 0 | 544 | 33.5 / 65.1 | 0.7 | 0.58 | 2802 |
| combined_no_yield | 2 / 1740 | 0 | 918 | 26.8 / 65.1 | 0.7 | 1.40 | 2803 |
| lean | 2 / 1740 | 0 | 776 | 23.2 / 61.3 | 0.7 | 1.08 | 2800 |

Dev seeds gave the same ordering (e.g. median 22.6 s concurrent, 10.5 s no ack, 12.0 s lean). The slow profile sits between the two shown. Full numbers are in [results.json](results.json).

## What the replay shows

- **Stopping speech must not stop reasoning.** Cancelling outstanding work on barge-in lost 1,154 of 1,739 tasks (66%). Dropping a figure that was cut, instead of re-delivering it, lost 1,013 (58%) and is the cheapest way to fake a low latency. The task layer has to survive any speech event.
- **The fence is necessary.** Without the revision, cancellation and ledger checks, callers heard 57 stale or wrong figures and 81 unrequested repeats. Every fenced policy heard none. Guessing an ambiguous referent instead of asking caused 35 figures for tasks the caller had cancelled and 59 misses.
- **Airtime, not the backend, dominates time to the answer with a fast backend.** Serial and six-way concurrent dispatch had the same median (24.2 s) on the default profile. Per-task acknowledgements were the largest cost: brief acks ("On it.") cut the median to 11.5 s and no acks to 10.8 s. With the deep backend, concurrency mattered: serial p95 137 s versus 67 s.
- **Small talk belongs in the foreground.** Delegating it gave a 9.2 s median reply under the deep backend, versus 0.7 s when a local reply had priority and the engine held the floor for it (`conversation_first`). Without that hold, a re-delivered figure started first and replies waited 3.8 s.
- **Turn yielding trades latency for overlap.** A 700 ms pause between utterances cut talk-over from 2.27 to 0.55 s per call and truncated figures by 63%, but added 8.6 s to the median. Natural-sounding yield needs a turn model, not a fixed pause.
- **Speculation and batching did not pay here.** Submitting on a partial request used 11% more backend attempts and changed the median by under 0.3 s, because the answer waited for airtime anyway. Batching three figures per utterance gave longer utterances that callers interrupted more.
- The best balance in this replay is `lean` (brief acks, conversation first, speculative revise): 12.4 s median, 0.7 s small-talk reply, no stale figures. It is a candidate, not a decision.

## How accurate must the barge-in classifier be?

[sweep_detector.py](sweep_detector.py) injects classifier errors under `lean` on the 500 evaluation calls ([detector_sweep.json](detector_sweep.json)). Stopping on backchannels is cheap: at a 50% false-stop rate the median rose from 12.4 to 13.6 s, and truncated figures from 1,005 to 1,125. The naive rule (any speech stops playback) cost more: 17.3 s. Missing real floor-takes looked *better* on latency (8.6 s at a 50% miss rate) because the assistant talked through the caller; talk-over rose from 1.6 to 2.6 s per call. Latency alone therefore rewards ignoring the caller. A detector comparison must report talk-over during floor-takes as a primary outcome, and missed floor-takes need a separate count before any tuning.

## Limits

Listening is perfect except for the backchannel classifier switch: intents, referents and endpoints arrive labelled. Speech timing is text length at a fixed rate, so "heard" means reached playback in the simulation. The caller model (gaps, 4 s patience, reactive interruptions) is constructed and drives talk-over and truncation counts. The backend's revise cost (0.6× a fresh query) is assumed. No naturalness judgement exists yet. Next steps: run the same tapes through recorded speech and a real recognizer (expM), replace labelled events with detector output, and put a real local or hosted reasoning backend behind `protocol.Backend`.

## Reproduce

Python 3.11.9, standard library only, no network. From this directory:

```powershell
python -B -m unittest test_engine      # 13 invariants, including tampered-log checks on the scorer
python -B run.py --check               # reproduces results.json (about 2 minutes)
python -B sweep_detector.py --write    # classifier error sweep
python -B run.py --trace six_concurrent --policy lean
python -B run.py --trace gen1013 --policy interrupt_cancels --profile deep_backend
```
