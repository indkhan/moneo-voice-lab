# Workstreams

[map.html](map.html) shows the same map with diagrams for people. This map lets several sessions work in parallel without colliding. Pick one workstream, read its entry points and the latest LOG entries it names, and do its next task. Update this file when a workstream's status or next task changes. [plan.md](../../plan.md) sets the direction. The [LOG](LOG.md) holds the evidence.

## How the engine fits together

```mermaid
flowchart LR
  mic([Microphone]) --> fe[Audio front end<br/>echo, isolation]
  fe --> listen[Listening models<br/>W1 recognition · W2 turn taking]
  listen --> fg[Foreground controller<br/>W3]
  fg <--> sm[Session manager<br/>W3 · expL]
  sm <--> be[(Backend adapter<br/>simulator · any LLM)]
  fg --> out[Speech output<br/>W4]
  out --> spk([Speaker])
  out -. clean output channel .-> listen
```

## Workstreams and dependencies

```mermaid
flowchart TB
  W6[W6 Data and references<br/>corpus, labels, Part 3 overlap set] --> W1[W1 Recognition<br/>Nemotron incumbent, adapter]
  W6 --> W2[W2 Turn taking and barge-in<br/>expP head arm promoted]
  W2 --> LIVE[Live call integration<br/>expJ]
  W1 --> LIVE
  W4[W4 Speech output<br/>Phonon vs SAPI, amounts] --> LIVE
  W3[W3 Engine and sessions<br/>expL, expN] --> LIVE
  LIVE --> W5[W5 Whole-call comparison<br/>Realtime, Gemini, FDB-v3]
  W2 --> W7[W7 Shrink and speed up<br/>later]
```

W3 and W4 need nothing from the others and can start now. The GPU is free: expP has finished. Only one session at a time should edit expJ.

| | Workstream | Status (2026-11-30) | Entry points | Next task |
|---|---|---|---|---|
| W1 | Recognition and personalization | Nemotron 3.5 streaming remains the incumbent in expJ. Earlybird trails it on proxy numbers. Parakeet Redux is a candidate for final verification | expM/streaming-asr, expO, LOG 33 and 36 | Score stable correct amounts and corrections on human-checked dev clips. Compare Nemotron alone with an endpoint verifier and a private adapter |
| W2 | Turn taking, barge-in, echo | `head-r3` promoted (LOG 42); `full-r3` catches every floor-take and fixes "mm-hmm" but has 3 late stops on the probe's dry echo. Live-call `--controller` exists (LOG 39). Run 2 not promoted (LOG 41) | expM/turn-taking, expP, expO presence, LOG 32, 34 and 37 | `head` confirmed on the test contributor (LOG 38). **Editing expJ now** (optional `--controller`, `overlap.py`; LOG 39: `head` passes 7/8 software overlap replays, CPU step too slow under load). Next: barge-in in the live call with real loopback echo. Semantic "has the caller finished?" judge on Nemotron partials |
| W3 | Foreground engine and sessions | expL fences stale results. Graph and flat join tie (expN) | expL, expN, LOG 31 and 35 | Collection-window merge of results, size-based routing, and linking a backend's question to its task ID |
| W4 | Speech output | Label-first phrasing is measured. Phonon first audio is 62 ms warm | expC, expJ, LOG 19 and 27–28 | Phonon vs SAPI on the cents ledger, interrupting inside an amount |
| W5 | Whole-call comparison | The comparator exists. No hosted score yet | expF/realtime-comparison, LOG 30 | Authenticated GPT-Realtime and Gemini Live runs. Check FDB-v3 license and data |
| W6 | Data and references | 4 contributors split train/dev/test. 53 clips matched to the script. Exports are empty | expF, audio/ (private), LOG 29 | Verify train and dev references in the review tool. Label Part 3 overlap clips (I1–I8: backchannel vs interruption) as a real-overlap evaluation set |
| W7 | Shrink and speed up | **Done for the controller (LOG 47).** expQ's 138k `transformer64-l2` student passed the held-out loaded replay 40/40 with no wrong amounts, at 4 ms per step on 2 CPU threads. Live call: `--controller student` | expQ, LOG 40 and 43–47 | Device capture with a person (double-talk through Windows capture processing). Independent recount of LOG 47 |

## Rules for parallel sessions

- Work on `main`. Run `git pull --rebase` before you start and before each push. Keep commits small, and stage only your workstream's paths.
- LOG entries are numbered and appended at the end. Take the next free number when you commit, not when you start.
- The GPU (RTX 3050, 6 GB) runs one job at a time through the [GPU queue](gpu-queue/README.md). Add GPU jobs there instead of starting them yourself. `audio/gpu-queue/status.json` shows what is running and what is queued.
- Private audio, transcripts, weights and run receipts stay under `audio/`. Only aggregate counts go into the repository.
- Long runs go through a detached launcher such as `expP/launch.ps1`, so they don't depend on the session that started them. Record the run ID and the status file here.

## Running now

| Run | What | Started | Status file | Expected |
|---|---|---|---|---|
| GPU queue | expP run 2: two `full` arms with more no-caller and quiet-echo episodes, 120 min each, then the SAPI probe (README "Run 2") | 2026-12-01 21:44 local | `audio/gpu-queue/status.json` | About 4.5 h |
