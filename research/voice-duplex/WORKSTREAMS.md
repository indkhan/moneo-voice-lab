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

| | Workstream | Status (2026-12-16) | Entry points | Next task |
|---|---|---|---|---|
| W1 | Recognition and personalization | **Promoted (dev + sealed 86 real-human test).** Nemotron 3.5 CPU streaming + algorithmic `LedgerResolver` (`expT`, 0.2 ms, `0` invented distractors) + selective Vulkan confirm-ASR (`parakeet-v3`, `parakeet-ultra`, `parakeet-unified-en`, `rumble-2-flash`). On 86 sealed real-human test clips (LOG 65), all 5 Vulkan arms passed Plan 7 (`0` invented, `0.0 MiB` spill; `parakeet_unified_en` & `rumble_2_flash_raw` `42/42=100%`, `parakeet_v3` `41/42=97.6%` at `66 ms` p50). Kyutai flush trick tested negative (LOG 62) | expT-ledger-biasing, expJ/audio.py, LOG 58–60, 62, 65 | Fix multi-token phonetic spans (`"a deca" -> "edeka"`) and single-clip FP guard in `LedgerResolver`; evaluate real mic owner session |
| W2 | Turn taking, barge-in, echo | **Promoted (dev + F3 + CallBench v1).** `Smart Turn v3 + SAVA` hybrid (`expV`, BSD-2-Clause, 8.3 MB CPU, `0 MiB` GPU, `2/40` cuts, `1/40` merges, `-80%` F3 merges, LOG 57) + causal PBFDAF AEC (`expJ/aec.py`) + locked Q3 `transformer64-l2` controller (`48/48` SAPI; Q4 `conformer64-l2` passed all SAPI gates on 11× less data, LOG 63). `0` backchannel false stops and `0` missed 20 ms deadlines on CallBench v1 | expV-turn-end, expJ/aec.py, expQ-controller-distill, LOG 47, 57, 63 | Owner real-room hardware capture with `live_call.py` + `aec.py` + `smart-turn-sava` |
| W3 | Foreground engine and sessions | **Promoted (dev + F3 + CallBench v1).** `SessionCall + expL` (`Rules + LedgerResolver` + fragment continuation stitching + overlap carry-over + compound multi-intent + negation polarity) lifted `F3` from `49/72 (68.1%)` -> **`68/72 (94.4%)`** with `0` stale and `3/3` writes (LOG 64). 3-family compact SLM shootout (`expW`, LOG 62): `Granite-4.0-350M` LoRA won SLMs (`94.7%` val, `76%` OOD, `0` wrong, `694 MiB`) and wired as `slm-granite`/`hybrid-granite` | expL-session-engine, expW-slm-interpreter, expJ/session_call.py, LOG 62, 64–65 | Fix `S10` `gold_events` spec bug in a future CallBench v2; expand `expW` LoRA data with colloquial writes/compounds if neural fallback is needed |
| W4 | Speech output | **Promoted (`--tts pocket --stream-tts`).** Kyutai `PocketStreamingTTS` INT8 (MIT, CPU-only, `0 MiB` GPU) + `financial_verbalizer` hit `40/40 (100%)` Stress-40 (`+60 pp`), `83–99 ms` idle TTFA, `0` leaked cut frames (LOG 61), and cut `F3` median completion by `-1.79 s` vs SAPI (`5.73 s` vs `7.52 s`, LOG 64) and `CallBench v1` by `-1.05 s` (`7.76 s` vs `8.81 s`, LOG 65). SAPI kept as zero-RAM control; Kokoro-82M dropped | expU-neural-tts, expJ/tts_engines.py, LOG 61, 64–65 | Add small-sample streaming-TTS prosody check on 4-digit balances (`2550 euros`) |
| W5 | Whole-call comparison | CallBench v0 `dev` (20) + `F3` (48, dev material) + frozen `CallBench v1` (`v1_sealed`, 24 unseen calls, 12 strata) completed (LOG 64–65). Best F3 stack: `68/72 (94.4%)`, `5.73 s` p50, `0` stale, `0` missed 20 ms deadlines; best `v1_sealed`: `30/40 (75.0%)` raw (`0` stale, `0` unauthorized writes, `0` missed 20 ms deadlines; `S10` had `2` spec-bug `gold_events=[]` penalties) | expS-callbench, FREEZE_V1.json, LOG 56, 64–65 | Owner live microphone evaluation (`owner_session.py` / `live_call.py`) and CallBench v2 spec fix |
| W6 | Data and references | All 3 splits processed with strict hygiene: `143` train + `40` dev (`expR`) + one-shot `86` sealed real-human `test` (`strong-model-test.jsonl`, `42/86` accepted, `44` unresolved kept in denominator, LOG 65). All private audio/transcripts strictly under gitignored `audio/` | expR-strong-references, expT/sealed_test_summary.json, LOG 65 | Collect additional real owner calls with local/German merchants (`audio/`) |
| W7 | Shrink and speed up | Locked Q3 `transformer64-l2` (`138k`, `~2.8 ms` CPU 2t) stays default; Q4 `conformer64-l2` (`151k`, `1.16 ms` CPU 2t) proved `11×` better sample efficiency on unseen SAPI voices (LOG 63). Full laptop GPU stack stays `<= 1,042 MiB` peak dedicated VRAM (`0.0 MiB` spill, `0` missed 20 ms deadlines) | expQ-controller-distill, LOG 47, 63–65 | Optional: train Q4 `conformer64-l2` on full 192k episodes if a faster/smaller controller is needed |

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
