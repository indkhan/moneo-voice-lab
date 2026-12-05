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

The [council plan](council/PLAN.md) (2026-12-05) sets the order: device capture, strong-model references, CallBench v0, then the integrated call. Controller training is frozen until the device capture reports and references exist. Only one session at a time should edit expJ.

| | Workstream | Status (2026-12-05) | Entry points | Next task |
|---|---|---|---|---|
| W1 | Recognition and personalization | Nemotron 3.5 streaming is the expJ streaming recognizer, but its incumbency rests on machine-consensus proxies; on the one true-text recording it got 6/17 code-right vs Qwen3-ASR + hints 12/17 (LOG 17) | expM/streaming-asr, LOG 17, 33 and 36 | Council plan item 7: endpoint confirm-check (Qwen3-ASR 1.7B GPU / Redux CPU) scored on strong-model references; may trigger a confirmation, never override |
| W2 | Turn taking, barge-in, echo | Barge-in: Q3 student in the live call (LOG 47, provisional). Turn end is still 360 ms of energy silence (`call.py:19`), which cut 4/4 hesitant requests (LOG 30). Untuned Qwen3 1.7B/4B are poor yes/no turn-end judges (council round 2, Neon) | expM/turn-taking, expP, expQ, LOG 30, 32 and 34 | Council plan item 6: 360/700 ms vs SAVA vs logit-read judge on timestamped partials |
| W3 | Foreground engine and sessions | expL fences stale results but is not wired into expJ; expJ cancels pending work on barge-in (`call.py:249-258`) and understands two regexes | expL, expJ, LOG 31 and 35 | Council plan item 4: integrated call (expL in expJ, no-cancel cut, tagger+rules vs ≤1.7B proposer + verifier), selected on CallBench dev |
| W4 | Speech output | Label-first phrasing measured; SAPI blocking gives 5.46 s p95 to the replacement figure (LOG 47) | expC, expJ, LOG 19 and 27–28 | Council plan item 5: cut + labelled repair × {SAPI, one streaming TTS} |
| W5 | Whole-call comparison | Owner decision: no hosted runs. Selection is on CallBench v0 (local arms only); Realtime comparisons stay qualitative | council/callbench-v0-draft.md, expF/realtime-comparison | Council plan item 3: freeze CallBench v0 and rebuild the heard-amount scorer (expJ's audit recognised 2/6 exact replies) |
| W6 | Data and references | 4 contributors split train/dev/test (143/40/86). 0 human-verified references. Owner decision: strong-model references instead of hand verification. Owner recordings moved to `audio/moneo-voice-tests` (junction at the old path) | expF, audio/ (private), LOG 29 | Council plan item 2: two-referee strong-model references (Granite, Cohere Transcribe, Voxtral; no NeMo, Qwen or Whisper) |
| W7 | Shrink and speed up | **Provisional (synthetic replay).** expQ's 138k `transformer64-l2` student passed 8 fixed conditions × 5 timing repeats (LOG 47) at 4 ms per step on 2 CPU threads. Training frozen per council plan | expQ, LOG 40 and 43–47 | Council plan item 1: device capture with the owner (`device.py` now loads the Q3 export with a hash check) |

## Rules for parallel sessions

- Work on `main`. Run `git pull --rebase` before you start and before each push. Keep commits small, and stage only your workstream's paths.
- LOG entries are numbered and appended at the end. Take the next free number when you commit, not when you start.
- The GPU (RTX 3050, 6 GB) runs one job at a time through the [GPU queue](gpu-queue/README.md). Add GPU jobs there instead of starting them yourself. `audio/gpu-queue/status.json` shows what is running and what is queued.
- Private audio, transcripts, weights and run receipts stay under `audio/`. Only aggregate counts go into the repository.
- Long runs go through a detached launcher such as `expP/launch.ps1`, so they don't depend on the session that started them. Record the run ID and the status file here.

## Running now

| Run | What | Started | Status file | Expected |
|---|---|---|---|---|
| — | Nothing running (GPU queue idle, 2026-12-05) | | `audio/gpu-queue/status.json` | |
