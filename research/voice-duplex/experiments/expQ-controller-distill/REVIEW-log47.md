# Independent review of LOG 47 (expQ Q3 promotion)

Reviewer recount from raw `audio/experiments/expQ/q3/` files with my own script (expM venv, CPU only). Aggregates only. This is a check of a timed software replay and a synthetic probe, not of a device capture.

## Verdicts

| Claim | Verdict | Recount |
|---|---|---|
| Student 40/40, every cell 5/5 | CONFIRMED | 80 run folders, 5 repeats × 8 cells × 2 arms, all with call.json and audit.json |
| `head-r3` 23/40 | CONFIRMED | per cell c0–c7: 5,5,2,0,5,1,3,2 |
| Missed / wrong / stale 0/0/0 vs 17/8/0 | CONFIRMED | same |
| Worst per-run p95 step / lag 4.0 / 4.3 ms vs 90.6 / 180.6 ms | CONFIRMED | student median step p95 3.0 ms; no `None` values in any student run |
| Slowest cut 460 ms | CONFIRMED | 460.4 ms; head's slowest successful cut was 440.1 ms |
| Replacement p95 5.46 vs 5.44 s | CONFIRMED | 5461.4 vs 5438.2 ms (+23 ms, gate +80 ms). Head's figure covers only its 23 passing runs |
| Audits verified | CONFIRMED | student 40/40, head 23/40 |
| `replay-score-…json` | CONFIRMED | matches my recount field for field; all 9 gates true |
| SAPI 48/48 floor-takes in all six conditions; 48/48 backchannels without echo; 36–48 elsewhere; 0 echo-only/early stops; max echo-only P(STOP) 0.04; 0 stops on the four words without echo | CONFIRMED | at the gate key `thr0.5_persist1`. Echo-only has only 2 runs per condition (12 in total) |
| "The four backchannels were new to every selection" | **WRONG** | see leakage |

## Leakage

- "sure", "got it", "I see" and "uh-huh" are all in expP `common.BACKCHANNELS`. `render.py` renders them with all 25 Phonon voices, train and dev, and they feed the Q1–Q3 training pools and both dev sets that chose epoch and threshold. "uh-huh" variants are also in `tts-nasal.npz`. They are new only to the SAPI probe and to the earlier replay development (LOG 46).
- The replay uses SAPI David, which training never used. `tts-nasal.npz` contains Phonon voices only. So the voices were unseen, but the words were not.
- The rest of the replay is not held out either. The request, the transport floor-take question and the call shape are the same fixtures whose failure in LOG 46 motivated the Q3 data design.
- Selection happened before the replay. `fit3.py` never reads SAPI or replay data. `lock.json` (17:19:25) was written before the first capture (17:19:29). The 80 captures ran in one session of 40 minutes, with a longest gap of 49 s, no errors in the log and no sign of reruns.

## Comparison fairness

- Both arms ran with `threads=2` and Nemotron, in alternating order `(index+repeat)%2`, which the capture times confirm.
- All 17 head failures have the same cause: `head-r3` stopped on the backchannel itself, about 200–300 ms after onset, at P(STOP) 0.5–0.6. One failing run had 0 batched steps and a lag p95 of 65 ms, so these are behavioural stops, not artefacts of CPU lag. They fit the teacher's known backchannel weakness (LOG 42).
- On CPU, `head-r3` also fails the 80 ms lag gate itself, so it is a weak baseline.

## Gate implementation (`score_replay.py`)

- The incumbent-cells gate uses the cells `head-r3` passed ≥4/5 in this run (c0, c1, c4). The proposal's gate preserves the seven passing cells from LOG 39. Here the gate is weaker than the proposal, but this does not change the result, because the student passed every cell 5/5.
- The step, lag, cut and replacement statistics drop `None` values, and missing audits count as 0 wrong or stale. Each of these could pass silently. Here `all_audits_verified`, `passed` and the absence of any `None` value cover them.
- `no_more_missed` against the head's 17 is close to vacuous.
- `capture` skips any folder that already has a `call.json`, so a rerun could hide a failure. The timestamps show none happened.

## Suggested LOG wording

- Replace "new to every selection" with: "new to the replay and SAPI selection, but these words were in the Phonon training and dev text (`expP common.BACKCHANNELS`). The voices (SAPI David) were unseen."
- Note that the 40 calls are 8 fixed audio conditions (one voice, one question) repeated 5 times for timing. They are not 40 independent calls.
- Note that the floor-take fixture was used for development in LOG 46.
