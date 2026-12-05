# Council round 3: Opus

## Verdict: RATIFY, conditional on two blocking edits

Verified against the repo: `call.py:19` (360 ms), `:36-40` (two regexes), `:249-258` (`cut()` cancels `pending`), `q_paths.py:15` (`q1`), LOG 47 (5.46 s p95) and LOG 17 (6/17 vs 12/17). All hold.

## Blocking

**B1. Item 2's example referees break CallBench's own exclusion rule. Applied as written, the plan would repeat the LOG 33 bias.**
- `callbench-v0-draft.md:48` excludes "every recognizer and close model-family variant on either side of the W1 comparison, including the endpoint verifier".
- Two of the draft's example referees are in excluded families:
  - **Canary** is NVIDIA NeMo/FastConformer, the same family as Nemotron (incumbent) and Parakeet Redux (item 7 arm, `challengers.md:30,48`).
  - **large-v3** is the same family as Whisper base.en, which is LOG 17's "today's choice" and Astra's hinted-Whisper control.
- A Canary referee would share errors with Nemotron and Redux, and those errors would get scored as correct. That is what `challengers.md:49` already warns about ("One teacher is from the Parakeet family").

*Replace* the item 2 parenthetical with:

> (two families sharing no developer, architecture lineage or primary training corpus with any W1 arm or the endpoint verifier. Today that excludes NVIDIA NeMo models (Nemotron, Parakeet, Canary), Qwen3-ASR/Qwen-based models and all Whisper sizes. Candidates on disk include Granite, Cohere Transcribe and Voxtral. Record any known shared training sources.)

**B2. The VRAM gate as a fixed "≤ 5 GiB" figure, measured at the cleanest desktop baseline, can pick the wrong slot occupant.**
- My samples (`audio/council/opus/desktop_vram_samples.txt`) show 3,047–3,189 MiB before the runs and 4,274–4,428 MiB between runs. The second range is unattributed.
- On WDDM, overflow spills silently into shared memory, which shows up as latency rather than a crash. An arm that passes at 3.0 GB could stall in the owner's real session.

*Replace* the first measured-constraint bullet with:

> The desktop held 3.0–3.2 GB idle and up to 4.4 GB (unattributed) during the council runs. Each run logs dedicated and shared GPU memory alongside the whole stack. Its budget is 6144 MiB minus the desktop p95 measured in that session minus 300 MiB, about 1.5–2 GB at best. Any shared-memory spill or budget breach fails the arm.

## Non-blocking

1. **"Never override" is a policy, not a measured constraint.** My n = 5, one-speaker run went one clip each way (Qwen 0.6B broke u21, fixed u15). Say so. Also log each recognizer's no-amount outputs: under this policy, that is the only place the choice of primary still matters.
2. **Human speech in the referee controls.** Draw ≥ 15 of the ≥ 40 controls from the owner's scripted readings (LOG 17 `call2`), labelled "script-known, human speech". Report referee accuracy separately for synthetic and human controls, since TTS-only validation can overstate it.
3. **Item 7 should count the spoken confirmation round-trip,** not just the ≤ 250 ms decode. Ten needless confirms per wrong slot prevented can lose on the north-star metric. Score both on CallBench.
