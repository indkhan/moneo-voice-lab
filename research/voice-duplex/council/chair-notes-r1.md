# Chair notes after round 1 (2026-12-05)

The chair checked the load-bearing claims against the repo at `f5fc620`.

## Verified
- `expQ-controller-distill/device.py:33,93` + `q_paths.py:15` resolve the **Q1** lock and build `arm + ".pt"`; the live call (`expJ-live-call/live_call.py:157-160`) loads the **Q3** `lock["export"]`. A device capture today would test the wrong model. (Astra, Neon)
- `expJ-live-call/call.py:249-258` `cut()` sets the cancel event and cancels the pending future on barge-in, contradicting plan.md ("stopping speech never stops reasoning") and expL's LOG 31 result. (Neon)
- `call.py:19` END_FRAMES=18 × 20 ms = 360 ms energy endpoint; `call.py:36-40` two regexes over a 7-row ledger. (Opus)
- LOG 17 (`LOG.md:448`): on the only true-text human recording, Nemotron 3.5 Streaming scored 19.4% WER / 6 of 17 code-right, behind Qwen3-ASR 0.6B + hints (9.9% / 12) and Whisper base + hints. LOG 33's 3.7% is a machine-consensus proxy. The W1 "incumbent" rests on proxy references. (Neon)
- `audio/reviews.sqlite3` review = 0 rows; train/dev exports empty. (all three)

## Consensus so far
1. Fix the device harness to the Q3 export, then run the frozen device capture with a person; freeze controller training until it reports; relabel W7 "provisional (synthetic replay)".
2. Human-verified references are the first prerequisite.
3. The integrated call (expJ audio + Nemotron/recognizer + student + expL sessions/fence + backend protocol + a real interpreter) becomes the main research object, scored on one call-level suite.
4. Replace the 360 ms endpoint with a semantic turn-end judge on streaming partials.
5. Amount-span-safe cutting / spoken repair.
6. Shelve speculative execution, subtotal reuse, graph-vs-flat sessions.
7. Native duplex model: comparator only, not foreground.

## Open disagreements for round 2
A. **GPU in the default call.** Neon: a shared 1.7–4B Q4 foreground SLM on the RTX 3050 (turn-end + small talk + routing). Opus: LM proposer + deterministic verifier, with tagger+rules as the control; kill the LM if < 90% exact or > 1% wrong proposals. Astra: parser stays as a control with a known abstention boundary. Settle: VRAM/latency budget, which roles the SLM takes, and the control.
B. **Recognizer incumbent.** Given LOG 17, should W1 reopen Nemotron vs Qwen3-ASR+hints (incl. as a GPU endpoint verifier) as soon as references exist? Streaming vs endpoint-verifier split?
C. **One scoreboard.** Opus's CallBench, Astra's 24 two-task calls, Neon's 20 multi-turn replays: merge into a single frozen spec (families, voices, splits, interventions, gates, scorer, deadline).
D. **TTS.** Neon wants Phonon/Pocket TTS streaming swap now; Astra/Opus emphasise cut-plus-repair. Order and gates.
E. **Training moratorium vs "floor student"** (Opus: distill an LM turn-end judge into the 138k student with a text-feature channel; Neon: no training until ≥60 verified clips).
F. **Minimum human evidence for promotion** (speakers, requests) and the competitor path (owner decision pending; see below).

## Owner decisions the chair is putting to the user
Competitor budget (hosted Realtime/Gemini Live), participant availability for device capture and extra speakers, and the owner's listening time for references.
