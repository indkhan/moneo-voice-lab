# Research Council — Round 2 (Neon)

## 1. Answers to Astra and Opus

- **Astra Q1 (retrain before capture?):** None. Fix `expQ/device.py:33,93` to Q3's `lock["export"]` (`c034e8ec06a0`) and capture human double-talk first; synthetic retraining before measuring Windows AEC ducking (`expQ/README.md:27-29`) risks overfitting dry echo again (LOG 41).
- **Astra Q2 (if oracle text loses the revised task, replace what first?):** `expJ`'s stateless turn path (`call.py:36-82,251-255`). Wire `expL`'s task-ID/revision/branch records (`expL/protocol.py`, `engine.py`) behind a deterministic verifier over structured edit intents.
- **Astra Q3 (native frontend winning preference but dropping cents?):** No (`plan.md:44`, `ROADMAP.md:48`). Preregister zero regression on wrong/stale cents (0 held-out, or ≤incumbent at <0.5% with matched coverage); preference breaks ties only after exactness, recovery, and real-time pass.
- **Opus Q1 (controller sprint proportionate; freeze W2/W7?):** Fixing LOG 39's lag (0.3–10 s → 4 ms, LOG 47) mattered, but 11 straight entries over-invested in STOP while `call.py:19` cuts 4/4 pauses (LOG 30) and `call.py:36-40` runs two regexes. Freeze W2/W7 until Q3 capture reports.
- **Opus Q2 (claim at $0 credits?):** None against Realtime; "match exactness, beat disfluency" is a hypothesis without matched audio/tools. At $0, drop "outperform Realtime" (`plan.md:11`); report CallBench + FDB-v3 + Gemini Live.
- **Opus Q3 (native duplex foreground on 6 GB?):** No. Tool-capable duplex models exceed 6 GB (~3.0 GB free on this desktop, §3) and interrupt/fill 51–74% of FDB-v3 turns (LOG 35; `architecture-review.md:42-52`). Comparator only.
- **Opus Q4 (LM+verifier vs tagger+rules?):** **Changed mind.** Put a deterministic verifier + abstention outside any extractor; use **tagger+rules** (`ROADMAP.md:97-103`) as control against a compact GPU proposer+verifier (never bare LM; LOG 30 had 16/36 wrong). Kill LM if <90% exact or >1% wrong.
- **Opus Q5 (human bar; does LOG 47 count?):** LOG 47 (8 SAPI clips × 5 repeats) is **provisional**, not promoted. See F.

## 2. Positions on Disagreements A–F

- **A. GPU in default call — Compromise (changed mind).** Round 1 assumed easy 6 GB headroom and 30–60 ms prefill. My RTX 3050 test (§3) refuted both for untuned Qwen3-4B: Windows apps use **3.02/6.14 GB** (~3.0 GB free); `qwen3:4b` (2.53 GB) leaves **360 MB**, fails zero-shot turn-end (11/24), and takes **187–216 ms** under JSON grammar. `qwen3:1.7b` (1.23 GB) coexists with CPU Nemotron + Q3 student, yet scores **50%** unpunctuated. **Compromise:** cap app VRAM ≤2.0 GB (≤5.0 GB total); drop untuned Qwen3 for turn-end; host ≤1 GPU model (~1.2–1.5 GB: tuned 1.7B proposer/small-talk behind Opus's verifier, or GPU ASR verifier if W1 earns it), controlled against tagger+rules.
- **B. Recognizer incumbent — Reopen on W6 dev.** Default `expJ` to `--asr nemotron` (`live_call.py:121`), but keep W1 open: on our only human-reference test (LOG 17, `LOG.md:448-456`), Nemotron hit 19.4% WER / 6/17 code-right behind Qwen3-ASR 0.6B+hints (9.9% / 12/17). Compare Nemotron alone vs + endpoint verifier (Qwen3-ASR 0.6B+hints, Parakeet Redux) on W6 amounts with absent-hint distractors (`plan.md:48`).
- **C. One scoreboard — Agree.** Adopt Astra's frozen **CallBench v0** merging Opus's 30 families (20 dev/10 held-out, 6 TTS voices + human subset) and Astra's two-task interventions (mid-request/tool/reply corrections, reversed order, ambiguous refs, backchannels, abstentions, approvals). Score heard figures (`expJ/amount_audit.py`), 0 wrong/stale, misses (15 s deadline), p50/p95 time to labeled figure, talk-over (`expL/README.md:90`), VRAM, xruns.
- **D. TTS — Compromise (changed mind on order).** Astra/Opus rightly prioritize LOG 28's 1.9 s truncation hazard, while SAPI's 4.4–5.8 s latency (LOG 28, 47) stays our largest clock cost. Wire CallBench v0 first, then run Astra's 2×2: `{SAPI, Phonon/Pocket}` × `{cut, span-safe repair}` with blind loopback audits.
- **E. Moratorium vs floor student — Compromise (changed mind on target).** Untuned 1.7B–4B SLMs failing §3 makes Opus's **unified causal floor student** (138k student + partial-text channel) beat polling a GPU LLM. **Hold moratorium first:** train only after (1) Q3 capture passes AEC double-talk, (2) W6 yields ≥60–100 verified dev clips with hesitations, and (3) an offline teacher beats 700 ms on human dev.
- **F. Human bar & competitor — Agree (two tiers).** *Provisional:* held-out synthetic families/voices + recount (relabel LOG 47/W7). *Promoted:* 1-person capture unlocks integration; ≥3 unseen speakers (≥40 interruptions + ≥40 backchannels or ≥60 turns, per-speaker) promotes components; `ROADMAP.md:94` (≥5 speakers, ≥150 requests, ≥95% two-listener agreement) gates headline claims. Request <$25 (~50 CallBench calls); at $0, retire "outperform Realtime" and use FDB-v3 + Gemini Live.

## 3. Assigned Evidence Task (Disagreement A)

Checked `audio/gpu-queue/status.json` (`idle`) and `nvidia-smi` (RTX 3050 6 GB, desktop baseline **3,020–3,070 MiB**). Built a 24-partial fixture (`audio/council/neon/partials_fixture.jsonl`, sha `2f3e3b2a...`: 12 incomplete, 12 complete from LOG 30/32 + finance partials) and benchmarked Ollama `0.40.21` `qwen3:1.7b`/`qwen3:4b` (Q4_K_M, `think: false`, `num_ctx: 512`, `temp: 0`) idle-CPU and alongside **Nemotron 3.5 Q8_0 (4 thr)** + **Q3 student `c034e8ec06a0` (2 thr)** streaming 160/80 ms CPU frames.

Command: `& "research/voice-duplex/experiments/expJ-live-call/.venv/Scripts/python.exe" audio/council/neon/bench_turn_end.py`
Receipts: `audio/council/neon/{turn_end_summary.json,turn_end_trials.jsonl,v1_unconstrained_summary.json,v1_unconstrained_trials.jsonl,bench_turn_end.py,partials_fixture.jsonl}`.

|Model (loaded CPU)|Mode (`asr_unpunct`)|Acc|Prem/Miss|p50/p95 ms|VRAM (total)|
|---|---|---:|---:|---:|---|
|`qwen3:1.7b`|v1 unconstrained 0-shot|12/24|12/0|**43.3/66.1**|1,232 MiB (4,367)|
|`qwen3:1.7b`|v2 JSON-enum 0-/4-shot|12/24, 12/24|12/0, 3/9|90.1/111.8, 77.9/102.7|1,232 MiB (4,369)|
|`qwen3:4b`|v1 unconstrained 0-shot|0/24*|—|**66.3/84.2**|2,525 MiB (5,643)|
|`qwen3:4b`|v2 JSON-enum 0-/4-shot|11/24, **18/24**|12/1, 1/5|167.9/190.2, 187.3/216.4|2,525 MiB (5,645)|

\*Unconstrained `qwen3:4b` emitted prose (`"First,"`, `"We are"`). Punctuated 4-shot (`raw_punct`): 1.7B 16/24 (1/7), 4B 21/24 (2/1).

**Findings:** (1) CPU coexistence holds: during the 80-chunk `4b` pass, Nemotron averaged **0.207 RTF** and Q3 student held **2.9/5.8 ms p50/p95** (Nemotron init briefly spiked p95 to 67.7 ms in the 32-chunk `1.7b` pass). (2) Untuned 1.7B fails turn-end (50%); 4B hits 18/24 unpunctuated (missing completed corrections like `"sorry i meant fifty euros"`), leans on punctuation, misses <100 ms under JSON grammar (raw `prompt_eval` is 18.7/47.2 ms, so logit-read would be faster), and leaves 360 MiB VRAM free.

## 4. Revised Ranked Plan

1. **Fix `expQ/device.py` to Q3 (`c034e8ec06a0`) + human capture** — 0 echo/pre-onset stops, recall ≤2 pp below `head`, backchannel ≤1 diff, catch ≤`head`+80 ms — if failed, default to GPU `head` (0.6 GB, LOG 43); defer retrain to W6.
2. **Verify W6 dev/train (≥100 clips) + Part 3 overlaps (2-listener audit)** — ≥95% amount/currency agreement, exported `dev.jsonl`/`train.jsonl` — prerequisite (fix protocol if <95%).
3. **Freeze CallBench v0 + wire `expJ`+`expL` (`call.py:251`, Nemotron default, tagger+rules vs GPU proposer+verifier)** — 0 wrong/stale heard, ≥90% exact held-out, 0 lost tasks, ≤5.0 GB VRAM, 0 xruns — drop foreground LM if <90% exact or >1% wrong.
4. **Reopen W1 ASR + endpoint verifier on W6 dev (with distractors)** — ≥90% exact amount+currency+merchant (≥+5 pp), 0 invented entities, ≤250 ms — drop verifier if Nemotron ≥90% or gain <5 pp.
5. **W4 2×2 TTS & span-safe cutting (`{SAPI, Phonon/Pocket}` × `{cut, span-safe repair}`)** — 0 wrong/truncated beliefs, ≥99% exact digits, ≥500 ms faster median, no worse p95 — drop streaming TTS if >500 ms outliers >5% or digit errors >1%; keep repair.
6. **W2 turn-end shoot-out on W6 pauses (700 ms vs SAVA vs logit-read/tuned 1.7B)** — ≤2% premature cuts at ≤500 ms median, beating 700 ms at ≤100 ms/partial — ship 700 ms + eagerness knob if none wins; distill floor student only if an offline teacher wins.
7. **W5 matched competitor run (CallBench audio + FDB-v3)** — paired exactness, 0% wrong/stale, disfluency retention, latency, cost — at $0 OpenAI budget, drop "outperform Realtime" (`plan.md:11`); report FDB-v3 + Gemini Live free tier.
8. **Recruit ≥2 more speakers (W6 → ≥5 speakers, ≥150 requests)** — per-speaker scores pass promotion bars — prerequisite for non-provisional promotion.
