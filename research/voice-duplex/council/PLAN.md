# Council plan (ratified 2026-12-05)

Synthesised by the chair from rounds 1–2 (`round1-*.md`, `round2-*.md`, `callbench-v0-draft.md`) and `owner-decisions.md`. Ratified by Opus and Neon in round 3 after their blocking edits were applied (`round3-opus.md`, `round3-neon.md`). Astra's round-3 review did not run (usage limit); the owner then made Neon the sole council member going forward.

## Diagnosis (agreed)

The lab has strong component evidence and no complete call. The barge-in student (LOG 47) works in timed software replay. The revision fence (LOG 31) works in a synthetic event replay. Everything a caller actually experiences still fails or is unmeasured:
- `expJ` cancels pending work on barge-in (`call.py:249-258`), contradicting plan.md and LOG 31.
- `expJ` ends turns after 360 ms of energy silence (`call.py:19`), which cut 4/4 hesitant requests in LOG 30.
- `expJ` understands two regexes over a 7-row ledger (`call.py:36-40`), and its heard-amount audit recognised 2/6 exact replies (Astra R2 probe).
- The p95 wait for a corrected amount is 5.46 s (LOG 47), dominated by blocking SAPI.
- No reference is human- or strong-model-verified. The recognizer incumbent rests on machine-consensus proxies: on the only true-text recording, Nemotron got 6/17 code-right against Qwen3-ASR + hints 12/17 (LOG 17).
- `device.py` loads the Q1 lock, not the promoted Q3 export (`q_paths.py:15`).

**North-star metric:** for every read the caller asked for, the time from their last word targeting it to the end of the complete, correctly labelled amount heard, with a 15 s deadline counting as a miss. A wrong or stale heard amount fails the call outright.

## Measured constraints from round 2

- The desktop holds ~3.0 GB of the RTX 3050's 6 GB (nvidia-smi, chair and Neon). The call gets **one GPU slot of ~1.5–2 GB**, not a whole 6 GB GPU. The budget is measured per session: 6144 MiB − that session's desktop p95 dedicated use − 300 MiB. Every run logs dedicated and shared GPU memory; any spill into shared memory or budget breach fails the arm.
- Untuned Qwen3 is not a turn-end judge: 1.7B scored 12/24 and 4B 18/24 on unpunctuated partials at 168–216 ms, and 4B leaves 360 MiB free (Neon, `audio/council/neon/`).
- Qwen3-ASR 0.6B + hints on the GPU takes ~260 ms per utterance, but turned "fifty" into "fifteen" on a correction that Nemotron got right. 1.7B got 5/5 at ~280 ms on one speaker (Opus, `audio/council/opus/`). A second recognizer may only **trigger a confirmation** when it disagrees, never override. This is a safety policy, not a measured result: the 5-clip test went one clip each way.
- The Q3 student and Nemotron keep real time on the CPU while a GPU model runs (student 2.9/5.8 ms p50/p95).

## Decisions

1. **Unit of selection = the integrated call on CallBench v0** (Astra's draft, frozen before any arm runs). Components are diagnostics.
2. **Training moratorium** on the controller until the device capture reports and ≥ 60 of the 183 train+dev clips have accepted references (≥ 30 of the 40 dev clips, reported separately; the 86 test clips stay sealed). W7 becomes "provisional (synthetic replay)" in WORKSTREAMS.
3. **Foreground interpreter:** tagger + rules is the control. A ≤ 1.7B structured proposer behind a deterministic verifier (slots, referent, ledger revision, approval, mandatory abstention) is the challenger. The LM is dropped below 90% exact or above 1% wrong proposals.
4. **The single GPU slot is contested on CallBench** between the proposer, a recognizer confirm-check, and `head` as controller fallback.
5. **Shelved:** speculative execution, subtotal reuse, graph-vs-flat sessions, dry-echo tuning, small ASR challengers. They reopen only if an oracle-text call misses its deadline mostly while waiting on safe reads.
6. **Native duplex models:** comparators only, if one fits the measured budget under load. None is nominated today.
7. **Competitive claim (owner):** no hosted runs. We build the best system for our use case and judge it on CallBench and human panels. Realtime comparisons stay qualitative.
8. **References (owner):** strong-model references from two non-candidate ASR families, validated on ≥ 40 known-answer clips. Labelled "strong-model", never "human-verified". Unresolved rows stay in the denominator.
9. **Hygiene:** move the owner's recordings and transcripts from `~/moneo-voice-tests` (21 GB) under `audio/`. Fix the stale "Running now" table in WORKSTREAMS.

## Ranked plan (about two weeks)

| # | Item | Deciding criterion | Kill / fallback | Cost |
|---|---|---|---|---|
| 1 | **Device harness → Q3 export with hash check; owner device capture** (seen speaker, feasibility) | expQ step 7 frozen thresholds | Fail → `head` on GPU in the slot; diagnose processed mic vs caller-only before any retraining | ½ day + 1 h owner |
| 2 | **Strong-model reference pipeline** (two of Granite Speech, Cohere Transcribe, Voxtral Mini 4B — all on disk; no NVIDIA NeMo (Nemotron, Parakeet, Canary), Qwen-based or Whisper model may referee, since those families share errors with candidates) | each referee ≥ 95% exact tuples on ≥ 40 known-answer controls (≥ 15 of them the owner's own readings of known scripts); 0 spurious amounts on silence; ≥ 60/183 train+dev clips accepted, ≥ 30/40 dev reported separately; 86 test clips stay sealed | If a referee fails, swap the family; if uncertainty can reverse a ranking, leave it undecided | 1 laptop day |
| 3 | **Freeze CallBench v0** (families, voices, split, triggers, scorer, gates) and rebuild the heard-amount scorer around two-referee decoding | scorer detects every planted wrong/stale figure on dev controls | — (prerequisite) | 1–2 days |
| 4 | **Integrated call**: expL sessions + fence in expJ, no-cancel `cut`, Nemotron default, tagger+rules vs ≤ 1.7B proposer + verifier | Selected on the **20-call dev split only**: 0 wrong/stale/unauthorized, within the per-session GPU budget with no shared-memory spill, 0 missed audio deadlines; proposer ≥ 90% exact and ≤ 1% wrong proposals | Proposer fails its bar → tagger+rules is the foreground; LM moves behind the backend | ~5 days |
| 5 | **Cut + labelled repair × {SAPI, one streaming TTS}** (2×2) | 0 wrong/stale assertions; ≥ 95% exact on 40 dev trials; TTS swap needs ≥ 500 ms paired median gain, no worse p95 | Drop whichever policy or voice fails | 1 day |
| 6 | **Turn end:** 360/700 ms energy vs SAVA vs logit-read judge on timestamped partials | ≤ 2/40 premature cuts and ≤ 2/40 merges, p95 within 250 ms of the faster fixed control | Ship 700 ms + "go on" backchannel | ½–1 day |
| 7 | **Recognizer confirm-check at endpoint** (Qwen3-ASR 1.7B GPU / Redux CPU) on strong-model refs with absent-hint distractors | No net rise in (wrong financial slots + needless confirms), ≥ equal coverage, 0 invented entities, ≤ 250 ms p95 added past Nemotron's final when run in parallel from the endpoint; spoken-confirmation time counted in the call clock. Redux on CPU scored separately as the no-GPU fallback | Drop if no net reduction or it loses the slot | ½ day |
| 7b | **One-shot sealed CallBench held-out** (48 calls, 72 reads) after items 4–7 freeze the stack | ≥ 65/72 exact reads, ≥ 22/24 both-answer calls, 0 wrong/stale/unauthorized, within GPU budget, 0 missed audio deadlines | Fail → report as-is; the held-out becomes dev material for CallBench v1 | ½ day |
| 8 | **Floor-student distillation** (STOP + TURN-END + partial-text channel) — only after 1, 2, 6 and if a frozen judge beat fixed silence | within 2 pp of the judge, ≤ 5 ms/step CPU | Keep the judge or fixed endpoint | 1 day GPU |

## Promotion evidence levels

- **Candidate:** passes CallBench synthetic held-out.
- **Device-feasible:** passes the owner device capture (seen speaker).
- **Real-caller default:** ≥ 5 unseen speakers, ≥ 150 read requests (≥ 30 each), ≥ 90% exact overall and per person, 0 wrong/stale/unauthorized; duplex changes also need ≥ 40 real corrections and ≥ 40 backchannels across ≥ 3 speakers. Until then every default is labelled provisional. **Open owner question: recruiting speakers.**
